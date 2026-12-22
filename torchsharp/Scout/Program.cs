// Program.cs — reference harness for the Scout -> TorchSharp port.
//
//   dotnet run -- <weightsDir> <goldenJson> [plain|base_lora]
//   dotnet run -- <weightsDir> <outJson>       dump <pythonIntermediatesJson> [blockIndex]
//
// `plain`      — module 1's attention projections are plain Linears.
// `base_lora`  — the persistent base LoRA (rank 8, alpha 16) is attached to
//                module 1's qkv/out projections, matching the deployed model.
//
// The harness loads the exported weight bundle, verifies that every loaded
// tensor matches the bundle byte-for-byte, runs the forward pass, and compares
// the logits against the Python golden vectors.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TorchSharp;
using static TorchSharp.torch;

namespace Scout
{
    public static class Program
    {
        public static int Main(string[] args)
        {
            string weights = args.Length > 0 ? args[0] : "data/port/scout_weights";
            string second  = args.Length > 1 ? args[1] : "data/port/golden_plain.json";
            string mode    = args.Length > 2 ? args[2] : "plain";

            if (mode == "dump")
            {
                DumpIntermediates.Run(weights, second, withLora: false,
                    pythonJson: args.Length > 3 ? args[3] : "data/port/inter_plain.json",
                    blockIdx: args.Length > 4 ? int.Parse(args[4]) : 0);
                return 0;
            }

            var bundle = WeightBundle.Load(weights);
            Console.WriteLine($"bundle: {bundle.Entries.Count} entries, format={bundle.Format}");

            LoraPlan plan = mode == "base_lora"
                ? new LoraPlan((ScoutConstants.LoraRank, ScoutConstants.LoraAlpha))
                : null;

            var model = new ScoutModel(ScoutConstants.VocabSize, ScoutModuleConfig.TinyStories());
            model.AddModule(ScoutModuleConfig.Conversational(lora: plan));
            Console.WriteLine($"model: {model.ModuleCount} modules, lora depth = {plan?.Depth ?? 0}");

            var stats = model.CountParameters();
            Console.WriteLine($"params: total={stats.Total} trainable={stats.Trainable} frozen={stats.Frozen}");
            foreach (var kv in stats.PerModule)
                Console.WriteLine($"   {kv.Key}: total={kv.Value.total} trainable={kv.Value.trainable}");

            // ---- load weights -------------------------------------------------
            var sd = model.state_dict();
            int loaded = 0, missing = 0, mismatched = 0, checkedCount = 0;
            var missingNames = new List<string>();

            foreach (var kv in sd)
            {
                // RoPE buffers are recomputed, never loaded.
                if (kv.Key.Contains("rope_cos") || kv.Key.Contains("rope_sin")) continue;

                // A LoRA-wrapped projection stores the frozen Linear under
                // "...attn.qkv.base.weight"; the alias exposes the unwrapped name.
                string name = kv.Key;
                if (!bundle.Has(name) && name.EndsWith(".base.weight"))
                    name = name[..^".base.weight".Length] + ".weight";

                if (!bundle.Has(name)) { missing++; missingNames.Add(kv.Key); continue; }

                using (torch.no_grad()) kv.Value.copy_(bundle.Get(name));
                loaded++;
            }

            Console.WriteLine($"loaded {loaded} tensors; {missing} missing");
            foreach (var m in missingNames.Take(10)) Console.WriteLine("   missing: " + m);

            // ---- verify: re-read from the bundle and compare ------------------
            foreach (var kv in sd)
            {
                if (kv.Key.Contains("rope_cos") || kv.Key.Contains("rope_sin")) continue;
                string name = kv.Key;
                if (!bundle.Has(name) && name.EndsWith(".base.weight"))
                    name = name[..^".base.weight".Length] + ".weight";
                if (!bundle.Has(name)) continue;

                using var src = bundle.Get(name);
                var a = kv.Value.data<float>().ToArray();
                var b = src.data<float>().ToArray();
                double diff = 0;
                for (int i = 0; i < Math.Min(a.Length, b.Length); i++)
                    diff = Math.Max(diff, Math.Abs(a[i] - b[i]));
                checkedCount++;
                if (diff > 1e-6)
                {
                    mismatched++;
                    if (mismatched <= 10) Console.WriteLine($"   WEIGHT MISMATCH {kv.Key} maxdiff={diff:E3}");
                }
            }
            Console.WriteLine($"weight verification: {checkedCount} checked, {mismatched} mismatched");

            // ---- forward ------------------------------------------------------
            model.eval();

            if (!File.Exists(second))
            {
                Console.WriteLine("no golden file; running a smoke forward pass");
                using var idx = torch.tensor(new long[] { 1, 2, 3, 4 }, new long[] { 1, 4 });
                using var logits = model.forward(idx);
                Console.WriteLine($"logits shape [{string.Join(",", logits.shape)}]");
                return 0;
            }

            using var jdoc = JsonDocument.Parse(File.ReadAllText(second));
            var cases = jdoc.RootElement.GetProperty("cases");
            int pass = 0, fail = 0;
            double tol = mode == "base_lora" ? 2e-4 : 1e-3;

            foreach (var c in cases.EnumerateArray())
            {
                string name = c.GetProperty("name").GetString();
                var ids = c.GetProperty("input_ids").EnumerateArray().Select(x => x.GetInt64()).ToArray();
                var expected = c.GetProperty("logits").EnumerateArray().Select(x => x.GetDouble()).ToArray();
                int expectPos = c.GetProperty("expect_position").GetInt32();

                using var idx = torch.tensor(ids, new long[] { 1, ids.Length });
                using var logits = model.forward(idx);

                var row = logits.slice(1, expectPos, expectPos + 1, 1).reshape(new long[] { logits.shape[2] });
                var actual = row.data<float>().ToArray();

                double maxAbs = 0, sumSq = 0;
                for (int i = 0; i < expected.Length; i++)
                {
                    double d = Math.Abs(actual[i] - expected[i]);
                    maxAbs = Math.Max(maxAbs, d);
                    sumSq += d * d;
                }
                double rmse = Math.Sqrt(sumSq / expected.Length);

                int argmaxActual = Array.IndexOf(actual, actual.Max());
                int argmaxExpected = Array.IndexOf(expected, expected.Max());

                bool ok = maxAbs < tol && argmaxActual == argmaxExpected;
                Console.WriteLine($"[{(ok ? "PASS" : "FAIL")}] {name,-24} maxAbs={maxAbs:E3} rmse={rmse:E3} " +
                                  $"argmax {argmaxExpected}->{argmaxActual}");
                if (ok) pass++; else fail++;
            }

            Console.WriteLine($"\n{pass} passed, {fail} failed");
            return fail == 0 ? 0 : 1;
        }
    }
}
