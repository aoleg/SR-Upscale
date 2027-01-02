// Signal files of which only the texts changed: the same numbers under another SHA-256. Plain C++.
#pragma once

#include <string_view>

namespace srup_app
{
    struct SignalHash
    {
        std::string_view before, now;
    };
    // A new text in a file that was given away needs a line here, or what was made with the earlier one is said to be made with another version.
    inline constexpr SignalHash kSignalHashes[] = {
        {"ccdc096ce9fded9da557b6d702c79f10f2f13f92a738555382814a05d18a7529",
         "2d859311f8369e3c95c2984da2f865b59a100bbe1b2343635f0ea9a9541f74c8"}, // signal-blurry-3-2b
        {"23c80c71dabeb7142c08369cb42b0a230367350f61c47697027b38e079f7fd2e",
         "c655376356f6a84e30f3c191e38670a56a9f83797330690bf9d27753c53fc560"}, // signal-blurry-3
        {"0ecd8bc045c69ff0386efa72a00f649a04fca7929d0e1468d7184a12662a5866",
         "631cee2a50691473e45bf5e7b01d880d08f0705e70831e74c516b77484689a10"}, // signal-bw-2-2b
        {"509a9d184813ad2d5e06f9b9b23ec62a6cdf641fb435cb6aedf4220cc1bc5aee",
         "c9e1d65f2979e52c77ffd7c9b225f6e455b3f0df95cb75c81d9970d42c19e25a"}, // signal-bw-2
        {"33a7f7675ed3c65dff9eebf0cccfbd0443be9ffdc8aa82a21a57d650a9bcfe67",
         "edd6f28329badb3e52984df88ee86526bd0f6412a99d775c61ed0ceec47892dc"}, // signal-gray-1-2b
        {"a2f6af834740acdb46575988a3bc893b74f0184b3e5f038576587ec57a87c44a",
         "3c605f8427d557f8b77f33be5472da93e1c535c2d4c61bf53f70f9464619779c"}, // signal-gray-1
        {"b3b0cd364187d2dd91b52f1243d6d19e0a534c2d7a120945cfb787ea626414d9",
         "7188d2843a13766dece14261aa848f5a1d9c65d08344d59acd5c74741d664ddd"}, // signal-kodachrome-1-2b
        {"9410727ddd0591ad7b7e7c0767d7ee7e26b22f8d9680c5f2b411e8ee485e59c4",
         "2d5e840735562a1c9951c06f14a8e3259802ee00572e493d3f9a1734c153831c"}, // signal-kodachrome-1
        {"a39b7fb52f9e8bc31d2158c199c44f416051c05a3cd220f3563fb91edbb537a1",
         "a758c6acbdf40964e54750dd43a08ac7fc388255d49c6684db0f57ab4ab86b62"}, // signal-modern-2-2b
        {"5d7d9160e5b61ec072585930685dfe325b2656b9402e0b576748bf86ae3ddabb",
         "639f7a1361d035cc276fd100c9c508ca7d35e23e7254ca2759b44b2aa30bb1e4"}, // signal-modern-2
        {"0c286a028342b413f12eaa5cf0143d1362f0887cfcd2bb95ee3d0309e7cda12a",
         "358f7f1125a6e1e9a3a1b5a0bd7f49a8bcdfa57d31d0b9c0d6b2d7b6f2290ccc"}, // signal-modern-6
        {"b01af53a252ae757ae92a17cb4e4fa7d144bed44f706654c8a1d8085ea05dd74",
         "8bd4c957ad5a57ae6955cb3f38377899cf28c5c6e29eb150c465a736b025470d"}, // signal-modern-cold-1
        {"16ef6a8dd78c16dcba098a6b662cd7644fdfe0b6a0c3ab902e6454a30b8b6938",
         "1bbc8e179f8ff92843f24d3bfa25caa41c30f8f195fb5f98c5d3d7ab623f5214"}, // signal-modern-warm-1
        {"427d322231cd046d67d51d4e755ba50b7e36ccb9051687ca5a2a2c2aa7b9103b",
         "52c9fe149bbb97e3159fd35bcca46b16452e2d2dfe6572afc9add673e01c130c"}, // signal-strokes-3-2b
        {"dda732d8caed8c40a7847efc33ce4396b172be7bcfa5731b55ee1eb51ed6cc9a",
         "84d6ef4f089c3413e768c031a89d0e76253329e2ba7896f4f1dddbc489a620c2"}, // signal-strokes-3
        {"d2de01159d2e3c44870c87301752ccfbac08bea63e763583bc9a033a22a9671a",
         "41459f0c9d0570e3ee9656fbe8cb2f79cf7405b4909b14a2e375e9ffaab92835"}, // signal-tones-2-2b
        {"03c59698ced2ec6c69d931371c84d6b9eff8735b84e575e81cee39dc553490c8",
         "b71243a6e984ac3a50764ccd1025bfc54ce7df70b78e82ed89bdd4be01f4ff24"}, // signal-tones-2
        {"5c31ead35f98856682a71d0b90b93407d0dc66657500359361b27d63db872e71",
         "fbbd08b9758532bf5c02ddfae945374e7284aefd2981bb6cda84525cd6169bd4"}, // signal-upscale-3-2b
        {"5cc59d3756155bb05178e2f5502c501b470bc822edb99fb701bba580a995c1b5",
         "59b86d0813bf4de7665371bc4b84a51c8e20080d9a5e1c3397ca4bce252f3687"}, // signal-upscale-3
        {"fa51ac17ad2ac6a1c3b781b3a59757d137eaf17f6d3e0a2b2e86d1b4504a3923",
         "78e76042eb0aa6c676b830e88c1a3397f113103c3bd60603962491f3858efd5c"}, // signal-vintage-3-2b
        {"706cd8dda039dd8f0f901c6177e822ed2cb904b16442b70cc935b8e0dceca1ba",
         "14aff6c0ad2e14124cc5cdcd49411349d4a2d709bd0919e1143ed15368c6b1d9"}, // signal-vintage-3
        {"e70d8f5b3ac68e4d4b78c575f4b5d01b43f2040774517f2beb800030ffb459cd",
         "51b77d8e3205588f6faebe2399c1e176ed50faf63efda5daa9485e76b133cc15"}, // signal-vintage-photos-1-2b
        {"f9248c11ba5de84a845221c7ac7df69dfba437433569e6c8e7db76e52787f929",
         "668a248a388749fcc5c67ae28ac282945b44da1bf7c99222b1355eb32d364bbb"}, // signal-vintage-photos-1
    };

    // Whether two files of a signal have the same numbers, by what records say of them.
    constexpr bool SameSignalFile(std::string_view a, std::string_view b)
    {
        auto const now = [](std::string_view of) {
            for (SignalHash const& h : kSignalHashes)
                if (h.before == of) return h.now;
            return of;
        };
        return now(a) == now(b);
    }
}
