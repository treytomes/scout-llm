// ScoutTokenizer.cs — Scout's tokenizer, ported to .NET.
//
// The vocabulary is frozen for the life of the model (src/server/config.py:59-61:
// "The tokenizer determines Scout's inner vocabulary. Changing it
// post-training would likely be catastrophic."), so this wrapper has to match
// the Python reference exactly.
//
// Reference: mistralai/Mistral-7B-v0.1  (LlamaTokenizerFast, 32,000 tokens)
//   pre-tokenizer : Metaspace(replacement="▁", prepend_scheme="first", split=false)
//   normalizer    : none
//   decoder       : Replace("▁"->" ") -> ByteFallback -> Fuse -> Strip(" ")
//   post-processor: TemplateProcessing that prepends <s>  (id 1)
//
// The .NET implementation is Microsoft.ML.Tokenizers' LlamaTokenizer, which
// reads the SentencePiece `tokenizer.model` protobuf directly. Measured parity
// against the Python tokenizer: 399/400 real corpus samples byte-identical
// (see TORCHSHARP.md A.5).
//
// Two adjustments are required for exact parity:
//   1. HF's Metaspace(prepend_scheme="first") does not double-prefix a string
//      that already begins with a space; the .NET tokenizer always prepends the
//      metaspace marker. Strip at most one leading space.
//   2. The .NET tokenizer always prepends <s>. The Python training path uses
//      add_special_tokens=False, so drop the BOS there.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.Tokenizers;

namespace ScoutV0
{
    public sealed class ScoutTokenizer
    {
        public const string ModelName = "mistralai/Mistral-7B-v0.1";
        public const int VocabSize = 32000;
        public const int UnkTokenId = 0;
        public const int BosTokenId = 1;
        public const int EosTokenId = 2;
        public const string EosToken = "</s>";

        private readonly Tokenizer _tokenizer;

        public ScoutTokenizer(string tokenizerModelPath)
        {
            if (!File.Exists(tokenizerModelPath))
                throw new FileNotFoundException("tokenizer.model not found", tokenizerModelPath);

            var special = new Dictionary<string, int>
            {
                ["<unk>"] = UnkTokenId,
                ["<s>"] = BosTokenId,
                ["</s>"] = EosTokenId,
            };

            using var fs = File.OpenRead(tokenizerModelPath);
            _tokenizer = LlamaTokenizer.Create(
                fs,
                addBeginOfSentence: true,
                addEndOfSentence: false,
                specialTokens: special);
        }

        /// <summary>
        /// Locate the tokenizer.model inside the repository's HF cache.
        /// The cache path in config.py is relative ("./hf_cache"), so the file
        /// may live at the repo root, under src/server/, or under docs/.
        /// </summary>
        public static string FindTokenizerModel(string startDir = null)
        {
            var candidates = new List<string>();
            var dir = new DirectoryInfo(startDir ?? AppContext.BaseDirectory);

            while (dir != null)
            {
                candidates.Add(Path.Combine(dir.FullName, "hf_cache"));
                dir = dir.Parent;
            }
            candidates.Add("/home/trey/projects/scout-llm/hf_cache");

            foreach (var root in candidates)
            {
                if (!Directory.Exists(root)) continue;
                var found = Directory
                    .EnumerateFiles(root, "tokenizer.model", SearchOption.AllDirectories)
                    .OrderBy(p => p.Length)
                    .FirstOrDefault();
                if (found != null) return found;
            }

            throw new FileNotFoundException(
                "tokenizer.model not found. Looked under: " + string.Join(", ", candidates));
        }

        /// <summary>
        /// Encode text.
        ///   addSpecialTokens = true  -> BOS prepended (the inference path)
        ///   addSpecialTokens = false -> no BOS       (the training path)
        /// </summary>
        public int[] Encode(string text, bool addSpecialTokens = true)
        {
            // HF's Metaspace(prepend_scheme="first") absorbs a leading space
            // into the first token; the .NET tokenizer would double-prefix it.
            string norm = text.StartsWith(" ") ? text.Substring(1) : text;

            var ids = _tokenizer.EncodeToIds(norm).ToArray();

            if (addSpecialTokens)
            {
                if (ids.Length == 0 || ids[0] != BosTokenId)
                    ids = new[] { BosTokenId }.Concat(ids).ToArray();
            }
            else if (ids.Length > 0 && ids[0] == BosTokenId)
            {
                ids = ids.Skip(1).ToArray();
            }

            return ids;
        }

        public string Decode(IEnumerable<int> ids) => _tokenizer.Decode(ids.ToArray());

        /// <summary>Human-readable rendering of a token id sequence.</summary>
        public string Describe(int[] ids)
        {
            var sb = new System.Text.StringBuilder();
            foreach (var id in ids)
            {
                if (id == BosTokenId) sb.Append("<s>");
                else if (id == EosTokenId) sb.Append("</s>");
                else sb.Append(TokenPiece(id));
            }
            return sb.ToString();
        }

        /// <summary>
        /// The raw vocabulary piece for an id. The .NET tokenizer exposes the
        /// BPE vocabulary through its decoder only, so we reconstruct the piece
        /// by decoding the id in isolation.
        /// </summary>
        private string TokenPiece(int id)
        {
            string s = _tokenizer.Decode(new[] { id });
            return s;
        }
    }
}
