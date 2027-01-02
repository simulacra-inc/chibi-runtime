// Written by tools/catalog.mjs: the files each name fetches, at the revision of its Hugging Face repository that this
// release was checked with. A revision of null is a model not uploaded yet, which fetches only from a URL given to it.
export default {
  "models": [
    {
      "name": "chibi-asr",
      "crate": "asr",
      "repository": "simulacra-inc/chibi-asr",
      "type": "int8",
      "revision": "bee9f64dd4298ae1edae0ddcab22ff058512387f",
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-asr-int8.gguf",
          "size": 30045184,
          "sha256": "bdf20f38572f970f72bda717acc3f0024db5cf0cf1217483dd848fe472cd50f1"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-asr-int4.gguf",
          "size": 17991840,
          "sha256": "1d64ede8a7e205bdfc69b4dc04fdbd890b17923ac7dbd490b4057d20a16abb05"
        }
      ]
    },
    {
      "name": "chibi-asr-v2",
      "crate": "asr-v2",
      "repository": "simulacra-inc/chibi-asr-v2",
      "type": "int8",
      "revision": "2d19ab92ee7da3c1cb4448407978530be47a1ffe",
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-asr-v2-int8.gguf",
          "size": 29275648,
          "sha256": "c9cfc0d38d46488c54743c1d4e20e9ab78cf1849d43ccd0d921f6099d00d34e1"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-asr-v2-int4.gguf",
          "size": 18726336,
          "sha256": "abacfdfbc4ebb1be0c9261d6a74cff04c186f297db67f54b21a09cdf31001281"
        }
      ]
    },
    {
      "name": "chibi-tts",
      "crate": "tts",
      "repository": "simulacra-inc/chibi-tts",
      "type": "int4",
      "revision": "f1d97065f3bd87586e2af41aef24e9acc8569c95",
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-tts-int8.gguf",
          "size": 5050656,
          "sha256": "38b778d93e4defa6567f4ecf976be129b7e39ae456b16996d4a2fe670a248b66"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-tts-int4.gguf",
          "size": 3100096,
          "sha256": "1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2"
        }
      ]
    },
    {
      "name": "chibi-yomi",
      "crate": "yomi",
      "repository": "simulacra-inc/chibi-yomi",
      "type": "int4",
      "revision": "d76d99c3c193db5bdd3086cb1723e80fb70749fd",
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-yomi-int8.gguf",
          "size": 11232544,
          "sha256": "340682bf27f951d72f36e963c93589c1267a05eaee698f82f9c539dc345feebc"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-yomi-int4.gguf",
          "size": 6764960,
          "sha256": "a3257c28c7c8666c9918bcd59e9865098d94382af58bb515198816bade85a873"
        },
        {
          "type": "words",
          "file": "words.tsv",
          "size": 193974,
          "sha256": "81fe65501b38d1428b8b23b721163d4cd80a2add9789f30fa1b66f799c0e5c3e"
        }
      ]
    },
    {
      "name": "chibi-llm",
      "crate": "llm",
      "repository": "simulacra-inc/chibi-llm",
      "type": "int8",
      "revision": "24b42ce1025c08974bf3689560afd748e1009015",
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/chibi-llm-int8.gguf",
          "size": 71323680,
          "sha256": "4629f42ca4353183c39101253eaa1a05ef811c18c42999d584748f9438bfba4e"
        },
        {
          "type": "int4",
          "file": "chibi-runtime/chibi-llm-int4.gguf",
          "size": 42135584,
          "sha256": "5730963c97b7448e2505051c3c75bed2f5f8b15f4cb02eafaa01571d5c45ac31"
        }
      ]
    },
    {
      "name": "maai",
      "crate": "maai",
      "repository": "simulacra-inc/maai-v3-small-jp",
      "type": "int8",
      "revision": "cee894471d2274f3c494980db58c58d46c074e3c",
      "files": [
        {
          "type": "int8",
          "file": "chibi-runtime/maai-int8.gguf",
          "size": 17280576,
          "sha256": "baad1c81ae097f1db28d5bd3fad9711eac56c350ae9d6071bc1a8a31909cb913"
        }
      ]
    }
  ]
};
