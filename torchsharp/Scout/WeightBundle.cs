// WeightBundle.cs — reads the exported checkpoint bundle (manifest.json + tensors/*.bin).
//
// Format written by tools/export_scout_ckpt.py:
//   manifest.json  { format, tensors: [ {name, shape, dtype, file, numel, nbytes} ] }
//   tensors/NNNNN.f32.bin  — raw little-endian float32, row-major
//
// Each tensor is memory-mapped with torch.from_file(..., shared: true) so a
// 350 MB checkpoint costs no resident memory until it is touched.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TorchSharp;
using static TorchSharp.torch;

namespace Scout
{
    public sealed class WeightBundle
    {
        public sealed class Entry
        {
            public string name { get; set; }
            public long[] shape { get; set; }
            public string dtype { get; set; }
            public string file { get; set; }
            public long numel { get; set; }
            public long nbytes { get; set; }
        }

        public string Format { get; }
        public List<Entry> Entries { get; }
        private readonly Dictionary<string, Entry> _byName = new();
        private readonly string _root;

        private WeightBundle(string root, string format, List<Entry> entries)
        {
            _root = root;
            Format = format;
            Entries = entries;
            foreach (var e in entries) _byName[e.name] = e;
        }

        public static WeightBundle Load(string directory)
        {
            string manifestPath = Path.Combine(directory, "manifest.json");
            if (!File.Exists(manifestPath))
                throw new FileNotFoundException($"manifest.json not found in {directory}");

            using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
            var root = doc.RootElement;
            string format = root.TryGetProperty("format", out var f) ? f.GetString() : "unknown";
            var entries = new List<Entry>();
            foreach (var t in root.GetProperty("tensors").EnumerateArray())
            {
                var e = new Entry
                {
                    name = t.GetProperty("name").GetString(),
                    shape = t.GetProperty("shape").EnumerateArray().Select(x => x.GetInt64()).ToArray(),
                    dtype = t.GetProperty("dtype").GetString(),
                    file = t.GetProperty("file").GetString(),
                    numel = t.GetProperty("numel").GetInt64(),
                    nbytes = t.GetProperty("nbytes").GetInt64(),
                };
                entries.Add(e);
            }
            // Aliases point at the same file under a different name. They exist so
            // a LoRA-wrapped projection ("...attn.qkv.base.weight") can also be
            // read under its unwrapped name ("...attn.qkv.weight").
            if (root.TryGetProperty("aliases", out var aliasArr))
            {
                foreach (var t in aliasArr.EnumerateArray())
                {
                    entries.Add(new Entry
                    {
                        name = t.GetProperty("name").GetString(),
                        shape = t.GetProperty("shape").EnumerateArray().Select(x => x.GetInt64()).ToArray(),
                        dtype = t.GetProperty("dtype").GetString(),
                        file = t.GetProperty("file").GetString(),
                        numel = t.GetProperty("numel").GetInt64(),
                        nbytes = t.GetProperty("nbytes").GetInt64(),
                    });
                }
            }
            return new WeightBundle(directory, format, entries);
        }

        public bool Has(string name) => _byName.ContainsKey(name);
        public IEnumerable<string> Names => _byName.Keys;

        /// <summary>
        /// Materialise a tensor. Returns a fresh (owned) tensor — the caller owns
        /// its lifetime. The mmap handle is released when the tensor is disposed.
        /// </summary>
        public Tensor Get(string name)
        {
            if (!_byName.TryGetValue(name, out var e))
                throw new KeyNotFoundException($"tensor '{name}' not in bundle ({Format})");

            string path = Path.Combine(_root, e.file);
            var dtype = e.dtype switch
            {
                "float32" => ScalarType.Float32,
                "float16" => ScalarType.Float16,
                "bfloat16" => ScalarType.BFloat16,
                "int64" => ScalarType.Int64,
                "int32" => ScalarType.Int32,
                "uint8" => ScalarType.Byte,
                "bool" => ScalarType.Byte,
                _ => throw new NotSupportedException($"dtype '{e.dtype}'")
            };

            // torch.from_file returns a flat 1-D tensor mapped from the file.
            var flat = torch.from_file(path, shared: true, size: e.numel, dtype: dtype);
            return e.shape.Length == 0 ? flat : flat.reshape(e.shape);
        }

        /// <summary>
        /// Copy a bundle tensor into a model parameter, in place.
        /// Requires no_grad because parameters are leaf tensors that require grad.
        /// </summary>
        public void CopyInto(Tensor destination, string name)
        {
            using var src = Get(name);
            using (torch.no_grad())
            {
                destination.copy_(src.to(destination.dtype));
            }
        }

        /// <summary>
        /// Write a model's state dict out in this bundle format.
        /// The key names match PyTorch's exactly, so the result is readable by
        /// the Python side as well.
        /// </summary>
        public static void Save(torch.nn.Module model, string directory, string prefix = "")
        {
            var sd = model.state_dict();
            var dir = Path.GetFullPath(directory);
            var tensorDir = Path.Combine(dir, "tensors");
            Directory.CreateDirectory(tensorDir);

            var entries = new List<Entry>();
            int index = 0;
            long total = 0;

            foreach (var kv in sd)
            {
                // RoPE buffers are recomputed on load, so they need not be saved.
                if (kv.Key.Contains("rope_cos") || kv.Key.Contains("rope_sin")) continue;

                var t = kv.Value.detach().to(ScalarType.Float32).contiguous().reshape(new long[] { -1 });
                var floats = t.data<float>().ToArray();
                var raw = new byte[floats.Length * sizeof(float)];
                Buffer.BlockCopy(floats, 0, raw, 0, raw.Length);

                string fname = $"{index:05d}.f32.bin";
                File.WriteAllBytes(Path.Combine(tensorDir, fname), raw);

                entries.Add(new Entry
                {
                    name = prefix + kv.Key,
                    shape = kv.Value.shape,
                    dtype = "float32",
                    file = $"tensors/{fname}",
                    numel = t.numel(),
                    nbytes = raw.Length,
                });
                total += raw.Length;
                index++;
            }

            var manifest = new
            {
                format = "scout-ckpt/1",
                tensors = entries,
                aliases = Array.Empty<Entry>(),
                total_bytes = total,
            };

            File.WriteAllText(Path.Combine(dir, "manifest.json"),
                System.Text.Json.JsonSerializer.Serialize(manifest,
                    new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
        }

        /// <summary>
        /// Load a bundle into a model's parameters, in place.
        /// Keys that are not present in the bundle are reported and skipped
        /// (the Python loader behaves the same way with strict=False).
        /// </summary>
        public static int LoadInto(torch.nn.Module model, WeightBundle bundle, out List<string> missing)
        {
            missing = new List<string>();
            int loaded = 0;

            foreach (var kv in model.state_dict())
            {
                if (kv.Key.Contains("rope_cos") || kv.Key.Contains("rope_sin")) continue;

                string name = kv.Key;
                if (!bundle.Has(name) && name.EndsWith(".base.weight"))
                    name = name[..^".base.weight".Length] + ".weight";

                if (!bundle.Has(name)) { missing.Add(kv.Key); continue; }

                using (torch.no_grad())
                {
                    kv.Value.copy_(bundle.Get(name));
                }
                loaded++;
            }
            return loaded;
        }
    }
}
