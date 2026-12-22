// DumpIntermediates.cs — C# counterpart of tools/dump_intermediates.py.
//
// Emits the same intermediate statistics so a mismatch can be localised to a
// single stage of the forward pass.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Scout
{
    public static class DumpIntermediates
    {
        public static void Run(string weightsDir, string outPath, bool withLora, string pythonJson = null, int blockIdx = 0)
        {
            var bundle = WeightBundle.Load(weightsDir);

            LoraPlan plan = withLora ? new LoraPlan((ScoutConstants.LoraRank, ScoutConstants.LoraAlpha)) : null;
            var model = new ScoutModel(ScoutConstants.VocabSize, ScoutModuleConfig.TinyStories());
            model.AddModule(ScoutModuleConfig.Conversational(lora: plan));

            var sd = model.state_dict();
            foreach (var kv in sd)
            {
                if (kv.Key.Contains("rope_cos") || kv.Key.Contains("rope_sin")) continue;
                string name = kv.Key;
                if (!bundle.Has(name) && name.EndsWith(".base.weight"))
                    name = name[..^".base.weight".Length] + ".weight";
                if (!bundle.Has(name)) { Console.WriteLine("  missing " + kv.Key); continue; }
                using (torch.no_grad()) kv.Value.copy_(bundle.Get(name));
            }
            model.eval();

            // Take the token ids from the Python dump so both sides see the
            // identical input (the tokenizer is ported separately).
            long[] ids;
            using (var jdoc = JsonDocument.Parse(File.ReadAllText(pythonJson)))
            {
                ids = jdoc.RootElement.GetProperty("input_ids").EnumerateArray()
                        .Select(x => x.GetInt64()).ToArray();
            }

            var outp = new Dictionary<string, object>();
            using (torch.no_grad())
            {
                using var idx = torch.tensor(ids, new long[] { 1, ids.Length });
                var x = model.Language.Embed(idx);
                outp["embed"] = Slice(x);

                var h = x;
                for (int mi = 0; mi < model.ModuleCount; mi++)
                {
                    var module = model.Module(mi);
                    var xIn = h;

                    var block = (Block)module.Blocks[blockIdx];
                    var bLn1 = block.Ln1.forward(xIn);
                    outp[$"module_{mi}_block{blockIdx}_ln1"] = Slice(bLn1);

                    var qkv = ((Linear)block.Attn.Qkv).forward(bLn1);
                    outp[$"module_{mi}_block{blockIdx}_qkv"] = Slice(qkv);
                    int B = (int)xIn.shape[0], T = (int)xIn.shape[1], C = (int)xIn.shape[2];
                    int hd = block.Attn.HeadDim;
                    var parts = qkv.chunk(3, -1);
                    var q = parts[0].view(new long[] { B, T, block.Attn.Heads, hd }).transpose(1, 2);
                    var k = parts[1].view(new long[] { B, T, block.Attn.Heads, hd }).transpose(1, 2);
                    var v = parts[2].view(new long[] { B, T, block.Attn.Heads, hd }).transpose(1, 2);
                    outp[$"module_{mi}_block{blockIdx}_q_reshaped"] = Slice(q);
                    var q2 = Rotary.Apply(q, block.Attn.RopeCos, block.Attn.RopeSin);
                    outp[$"module_{mi}_block{blockIdx}_q_roped"] = Slice(q2);
                    outp[$"module_{mi}_block{blockIdx}_v"] = Slice(v);
                    var o = torch.nn.functional.scaled_dot_product_attention(q2, Rotary.Apply(k, block.Attn.RopeCos, block.Attn.RopeSin), v, null, 0, true);
                    outp[$"module_{mi}_block{blockIdx}_sdpa"] = Slice(o);
                    var o2 = o.transpose(1, 2).contiguous().view(new long[] { B, T, C });
                    outp[$"module_{mi}_block{blockIdx}_merged"] = Slice(o2);
                    var attn = ((Linear)block.Attn.Out).forward(o2);
                    outp[$"module_{mi}_block{blockIdx}_attn"] = Slice(attn);

                    var resid1 = xIn + block.Drop.forward(attn);
                    var bLn2 = block.Ln2.forward(resid1);
                    outp[$"module_{mi}_block{blockIdx}_ln2"] = Slice(bLn2);
                    var mlp = block.Mlp.forward(bLn2);
                    outp[$"module_{mi}_block{blockIdx}_mlp"] = Slice(mlp);

                    h = module.forward(xIn);
                    outp[$"module_{mi}_out"] = Slice(h);
                }
                var logits = model.Language.Logits(h);
                outp["logits"] = Slice(logits);
            }
            outp["input_ids"] = ids;

            File.WriteAllText(outPath, JsonSerializer.Serialize(outp, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine("wrote " + outPath);
            foreach (var kv in outp)
            {
                if (kv.Value is Dictionary<string, object> d && d.ContainsKey("absmean"))
                    Console.WriteLine($"   {kv.Key}: absmean={d["absmean"]}");
            }
        }

        private static Dictionary<string, object> Slice(Tensor t, int n = 8)
        {
            var flat = t.detach().to(ScalarType.Float32).reshape(new long[] { -1 });
            var arr = flat.data<float>().ToArray();
            double sum = 0, absmean = 0;
            foreach (var v in arr) { sum += v; absmean += Math.Abs(v); }
            return new Dictionary<string, object>
            {
                ["head"] = arr.Take(n).Select(v => Math.Round(v, 6)).ToArray(),
                ["sum"] = Math.Round(sum, 5),
                ["absmean"] = Math.Round(absmean / arr.Length, 6),
                ["shape"] = t.shape.ToArray(),
            };
        }
    }
}
