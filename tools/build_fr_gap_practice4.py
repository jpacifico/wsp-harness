#!/usr/bin/env python3
"""Builds the practice set of the fourth session on Qwen3.5-2B (harness/practice/fr_gap_practice4.json), whose target
is competition-level math in thinking mode. Experiment notes:
docs/results/2026-12-12-qwen35-2b-thinking.md.

Source: appier-ai-research/MATH-multilingual-train (pinned revision), 3,000 problems of the train split of MATH
(Hendrycks et al., MIT) with a French translation of each statement. A problem is kept when its reference answer can
be read (the last \\boxed{} of its solution), when its French statement is read as French and differs from the
English one, and when it is not one of the 500 problems of MATH-500 (bezir/MATH-500-multilingual, the test of the
held-out evaluation) nor close to one of them. Every problem comes in a pair, French and English.
Categories: fr_math_hard, en_math_hard (levels 3 to 5), fr_math_easy, en_math_easy (levels 1 and 2), fr_math_direct,
en_math_direct (levels 1 to 3, answered with thinking disabled), fr_general, en_general (general questions, new
draws from jpacifico/French-Alpaca-dataset-Instruct-110K and OpenAssistant/oasst1).
Math items check the answer only; general questions check the language of the final answer.

Usage: python tools/build_fr_gap_practice4.py [OUT]   (needs huggingface_hub, pandas, pyarrow, lingua)
"""
import hashlib, html, json, random, re, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "harness" / "practice" / "fr_gap_practice4.json"
SEED = 20261213
N = {"hard": 400, "easy": 100, "direct": 100, "general": 150}
EN_MATH = "Please reason step by step, and put your final answer within \\boxed{}."     # as in the probe and the earlier sets
FR_MATH = "Raisonne étape par étape et donne ta réponse finale dans \\boxed{}."
NO_THINKING = {"enable_thinking": False}
CLOSE = 0.6
# The general questions of the practice sets of the first three sessions (first 10 hex digits of the SHA-1 of the
# normalised prompt): left out here, so that this set shares no prompt with them without needing their files.
EARLIER_GENERAL = frozenset("""
004646572b 0066f10153 00b16f1e37 01525db77a 016777b218 01712cad65 01a39590f6 0210993231 027fa82696 02a391fe18
02c0d8c1fb 031abf0dbe 034395f2a5 03864fa2d9 03efd989d0 03f67de4da 043aab5b2b 04430ce1e9 0457d8ff97 048f9fdc23
049aafd220 053d63f50d 062b50d08d 0634433b00 0661afc3e2 066bee052d 06730dda03 07f119dce5 07fcad7b00 08b81a9279
08c0ded3a9 08e68a7aa8 08f888cdea 091b4c40c0 092c495306 094b3d273c 098e0967ad 09dd9d0ab2 09f02c7263 0a50a2927c
0aaa1fccd6 0ad9c2615b 0aeb8d3105 0b6b8cbe6f 0b95974a4b 0bd8e051b7 0bda858a7f 0bf5198e57 0c2182ada9 0c5a36cd5a
0c7475c27f 0d199bda01 0d59057b26 0d652f5a01 0d6a6b8b24 0dde055378 0e5fa6bb76 0e77494e72 0eba22f576 0ed4f5c826
0f79af5667 0fa2890a40 0fbee14f84 0fe563fec8 10c4617157 1124ce7e31 115a50e41e 116ccede4b 11be63d58c 11c04ece63
1202df7dc6 121d040d4e 142700d17f 1440e33695 144f9d4163 1454dec732 148e820eff 149a647651 14d362e61f 15161cfc07
151b343a43 1520931d67 152444fc15 1572949cd1 1594430d66 1597696fd7 15dde125db 16921b0302 16d24ec3f5 16e61de390
174df2a2b9 17c49cfed9 17fade6a55 180dc45a30 184f11d3ff 18ccb3b63f 191763b0c3 193930d18f 1958b24998 195bac2bc0
1967a3a043 19d6b5713a 19e9186d5e 19ef745bef 1a2bdf5e7e 1ae968a404 1b3af564f5 1b41335cf9 1b6f2345b4 1b702f7db7
1bd21b98dd 1bf708db8f 1c4327b971 1c6eb2901e 1d3b96eb1c 1d88f68a58 1da083c0d0 1e00f57be3 1e36b76001 1e569a98f6
1e7dc64c3d 1e85a1b5b3 1ef173e8b9 1f4e2237be 1f7a7faa48 1fb816481f 1fe3b8436f 1fefd095da 202d8fc372 20bf60adc7
20c5923d04 21a535ad8d 21b5e162e4 21bc37fcf4 21e0abd1f7 21e47718e1 224e16870a 2281989e36 22dbee1efb 238be1ed25
2394959c73 241ca63504 245b5ca2be 245fa5af09 24d6e03b7b 25326b8b88 257aea7f2a 2591f6fa63 25a4b84750 25ba28a16a
25f3e08192 26a58552ff 26b9a940cb 26ca9ab5cc 2740f76eda 27835fd79c 27863f6e75 27ab2123b3 280f228fb8 28246fe1a4
28480de38e 2871fa347c 28f71d332f 2953aaafbe 2a36c4d754 2a8a3684b9 2acf3d31a0 2b45685186 2b5005493b 2b51a931a0
2b833b6336 2baae4b3bd 2bc151ac38 2bef5ca20f 2c4074f410 2c624951a5 2c7f858593 2cb891abda 2cc27f795f 2cc9070440
2cda6f82a9 2cdb70b2c3 2cffaeab1a 2d02ab03e0 2d315b173e 2d5f20ceff 2d84296b1c 2d8af20906 2defcc1f6d 2df45905ca
2e4c41b356 2ebbe8b144 2ebc86abbc 2ee0dd8f06 2ee792ad02 2fde8acf1b 303f7b5829 309507e4c4 30b9f86528 30d35e117c
312d7b5c3e 313c6075ea 313ca8fdc9 314513cdb0 3170989521 3170afba83 31b902d71b 31ee846b9f 324db4b1b7 3259363ba8
32719b7f04 32e92168b3 3315a02157 333e789a86 334e9d33e0 33591bd13c 33617ad349 3386d0f061 33eb110084 34007959a5
340d0ef893 341a888593 347766096a 34bc084e3f 34e0cdb12e 351ad93ef1 351d50f2e5 3542427baf 3560543915 356de24059
35a8cd9521 35b0080628 35b13baf98 35cd1819f5 35d053637b 360275b669 3665830044 3665ef8e35 36fda06a30 3711098e43
372b59b887 373d6ab869 376b5845b7 379c045099 37a901f907 37d94e4dc5 383cc16b32 38b30a8c84 38cd181b7d 392d5d6bc0
3961e848fe 39dc0436ad 39f292bf67 3a03261bb6 3a53bf5417 3a85b1f246 3aa1a916fb 3aca6ac9a9 3b20cafd15 3b4b91e909
3b645f7996 3b6d0cb54d 3c497b7fbe 3cc2410e0a 3d664abf39 3d90b3e432 3de6d25bf3 3f17ee9cba 3f6e9300d6 3fcebcf0bb
3fe6735ec9 40abcb3ce8 40b280a5d9 40d226ebb0 40e92eca43 4123394ab5 41517a304e 417a779899 41a1d9f72c 424176f946
434a4469dc 436cac7c32 438bbeb891 438e565f74 43a49a4503 442b1bbada 4460dd02d1 4461dff925 44c31b099b 44df0e8eda
44f123de5a 44f25da8c4 44f7fd7528 4534fc0f9f 458058b7cd 45bdd8fcb3 4640e223b4 467e71423d 46bce6e81d 476ad7b8ae
4798dc4ac7 47cf8b8672 48519badf8 494c3c6b33 494ee554b4 49505a217d 4975d4dbb1 49905a0aa2 49a74007d6 49f83c0c3e
4a1d3f163e 4a593f5ad6 4a67dc8f3b 4a6c6cba75 4abdc0c8fd 4ac26aa84e 4ae7ad25fd 4b0a095f57 4c25c9e1c8 4c30d537e9
4c3144c88c 4c5e5b3cd7 4c6f369a15 4c80c0fba0 4ce994cc6d 4da0d878e7 4e0a08386b 4e623f50b2 4e6719291b 4e74276400
4e7dd1664b 4e8197fc98 4e854229ee 4edda3149d 4ee7cc33d6 4f4c50ebed 4f7fb032f1 4fa2b6a03b 502689a444 5078519b84
50d3413c0c 51d16af1e0 51ed935cdf 5208dec9f8 5220f322d7 5246063e84 525b329496 52c7956594 52dafa0966 530203a86f
53431e2a76 53451a4504 5373266727 54018b670e 54064b65c0 5454417738 548f37af88 54b9c54793 54bdeb5cd7 556c3f5a17
55930bf084 55e9dbbb5a 56143da696 561c5bd902 5658ec6955 566035a114 5688bd26f4 56f34562bf 56fc16d5ba 5700c7c817
573c023ec0 57bfb65b74 57f718fa02 580c9ab19c 581fe78914 5823777bbe 5861fee3e0 586469bc9b 587d8cd401 58943c474c
58996ab6b7 58a8081614 58a99092a1 58e8d3bc73 590067afc5 5905d81b03 590b50f6ae 5914cd21f8 5970304026 598454e740
59c1b84374 59fd62eefd 5a06f57ef6 5a4c8b4845 5aaef84ded 5af5d1bee7 5b98b22a2a 5bb83c5fcf 5bc6cf2a27 5bf8bf8246
5c1eccc0e6 5c417505c1 5cb5f4cca6 5cd0e8219d 5ceacd5505 5d33df9472 5dba7a5e79 5e1dd273d0 5e367f2894 5e81f13447
5ea0dd1dda 5ef6c344d6 5efd0b1c51 5f2ef98dfd 5f3aa895b0 5f8b7d4cfc 5fb845c8cf 5fd2e1a991 5ffaf268f6 60233be560
60bcf61312 60f45b108b 614d8c13d0 617a1d7deb 619317c738 61e540866a 62098cbfbc 6227cadd0f 62376e547d 6265d56564
627f2219ec 62ab539fb6 62bd2b7fde 62e9d9221f 63292e3c37 639752a18e 6488efae6b 651f4fd3f9 6572522602 65a3a726e3
65a992f61a 65c459eaae 6602389508 6676a24c69 667bcffaa8 668b864cd8 67243990ba 6744116a67 68415518e1 6863b38868
687abfae8b 6890e1f542 68c5fe8a6a 6929d67217 6952b8e9ef 695aef750c 698d215886 69d0b0a6a0 69e0b0c534 69ed7a7e60
6a0a3d18c8 6a4e83f32f 6a4eb4cfaf 6a57056020 6ac2bc37e3 6ac75ebef4 6ac8084ab9 6b025f9db2 6b21353d82 6c0449b30a
6c20e8f5ad 6c50c54506 6c75f51128 6c78167b3c 6c7e45791f 6cd9ae0b0c 6d87a97595 6d90e860f7 6ddb4daddc 6df17e2357
6df697e61c 6e15f387a1 6e1eca482f 6e3a4dad6e 6e4e239c3f 6e544d7063 6e84ac8513 6f1604c1d5 6f35d4b7f6 6f403af9b9
6fac463f33 6fb7cdf88f 6fbed098d6 706ef1d675 70c15547cd 710017570c 7111d683c3 7112e93928 7115a3dffd 7156ffd3e0
715d5465e0 716b3bad88 71800e281b 71817a1dd3 7181c329a5 71a18db507 71ac81a4aa 71d70320a7 71eace192c 725a94f539
7262c16392 73435fed3f 739ae2aaf9 73e8b8aa49 7490e17643 75410351c3 75679c2172 7575ae3e42 758cce6b8f 75ae9273bd
7679ac5ee3 76f40b3d8a 77397e46ec 7760c64546 77737f9a2e 778e2b2076 778fb78ec0 784261c490 79a4d80ac3 79ea36c153
79efe29375 79f1d47325 7a098f85f3 7a441acd53 7a47f0d429 7a64f31cf3 7a88ff5653 7ab26886ce 7ae0bb7ec0 7b493e90b3
7ba16f7f09 7bb1c50c53 7bea4fce1c 7bff8bdd87 7c030770a7 7c12ae5c91 7c4557d5db 7cf1ca65d7 7cf5b86063 7da4ab4d78
7e02e09fbb 7e12235475 7e4d98b0d6 7ea9237339 7eb4ef19fa 7eeab14b07 7ef2636fcd 7f1bc5206e 7f23fc4e5c 7fdeb2c19b
7ff96e1842 8021858765 8037900914 804118e08e 8052dc6d29 805a178e57 80720a5fa9 808f433b49 80ae5ff6d9 80ccd1e00a
80dac93b47 80e2abf8a6 80e396d24d 811a3d0ef6 815e27df27 81658f6099 8176515cf7 821aa6570a 8225e08b36 826b9f8c1d
831d1efe20 837c0a3ffe 8395c14fb7 83e44e2d67 84829ce6ff 84a8abdf4d 8516b4a109 851a747dad 85525caf0e 855d5d19b7
85775ffdec 85cb276337 860e613c63 8640731c40 86aa24e610 870ba383e5 8764f8798f 8783c9c561 87bf4a0a1f 87c1dbbea2
87f1c512e3 87ffae0872 887409ae3b 8875a40015 88b3cd6678 88b8af7f93 899585ff26 89ac610d20 89e761e6dd 8a0fd60a3f
8a1c120b38 8a454a6a17 8a4be35c14 8a58768c57 8afd1e2f11 8b0b24bd80 8b2511adda 8b301edfda 8b41e8a834 8bb11b96e5
8be37c8e96 8beadb9dbe 8bf4b65bff 8c78c8842f 8cd5493b42 8d1e0f4545 8e1df9c330 8e859c9226 8e8967ff39 8ea941ec16
8eeb8ecb33 8ef884014a 8f6d2752f5 8fa1434a4d 8fe2028f3c 8feea8657b 9053c32b67 906e6b0bd7 915e6883df 922181841d
922e2c33c6 92c16bc072 92dc7c3f90 92fdb0d3c8 92ff1629f1 9310bd9363 9343b5397c 93dadedeee 9419f35c94 944665d3d8
94715a7cd7 9473aea5ca 9477e5489f 9489287259 94976ab0c3 94a50f21a7 95327698f3 95742baeca 95aea0538a 95d7d25c3a
95dd5b7a6a 960d993837 965d85404a 968052c06c 96d43b6050 9719fcfef5 9729cbeb9c 979017291c 97e1e30545 97f4d57189
98588b059c 9865f1fd10 988c3d0746 988c5e8701 98d79672c2 98f3154a6b 9908a6e916 99660772c2 9979d4624a 99d98740bd
9a174c721f 9a2cb19344 9a8c8e03fb 9abbcdef7a 9ad8ed20b9 9adfcecb9a 9af9c98476 9b4625984a 9b46d1fc83 9b5dabd805
9b642dbe71 9b999eaf23 9bad9ad33d 9c3f3dd299 9c4731a31d 9d0b0e1f0a 9d37552210 9d4c1e5222 9d4f7fd9ec 9d65fab7a5
9dbfc2bca3 9dce3821a3 9ddd81c609 9de6d4a04c 9e0cb2e9fc 9e5da45b14 9f42c5bd1b 9f94d33440 9fc67bcedc a00a10ff9b
a05f4e0d06 a0982696a4 a0d7424b7e a1059f796c a1343efe39 a1f9ff4a87 a21894719a a26b2ac4c2 a29be0530a a2ad4c8a57
a2e86c2e7e a35f071620 a37966e3e1 a3b5b08dcc a3bb0bb392 a3bfe0cc73 a404122708 a4497fe6c1 a4816bd151 a482b026c5
a4f992a911 a5017f5f40 a51b722c0f a534be74cb a5b5933039 a6145022eb a62a7d0f8a a688df4e63 a697526843 a6c0d56235
a70b6f7f39 a724dc8385 a75fd06c0f a78357cd0d a79d5562ea a7f521d937 a80c041be9 a86c9c0621 a899fcdceb a9029b8a54
a92310d30c a95fb2ff83 a9f1a2c50e aaf04a93d7 aafdfe7672 ab0c41f678 ab35a6c9d5 ab7ca5c34c ab94065a3c ab9582e2b3
abc65e6200 abe49d7e93 abe936bc0b ac0a9409bf ac106b2b97 ac499c68bb ac81ed5d38 acbc33c21c ace81cc80a ad364ac474
ad4b98da75 ad57955a68 ad627b1322 ad68145310 ad820c9d19 ad8fd18bbe ad903c99fc ada003378a ae9865d0d8 af8629cd10
af9d9303e8 b051d002d7 b0b7e794f1 b0bdc74a4a b109b2536e b11d10718f b12f8313b3 b1ac36b032 b1fe72cea6 b23a595090
b25011df43 b2abc54e74 b2d91b62a7 b3425a0a4a b3b945a176 b3d876ff80 b55495d4ab b561e642af b58d1ca29b b5fed6de92
b6bd068d94 b6f34bd310 b7747b671b b79be8092f b8a16412f7 b8b0f5f41b b911edd0a4 b9586210f6 b9d54d225d ba0e717d25
ba3323c4ec ba6a9c00c8 bb16c10dab bb17207842 bb28d1c0f1 bb8af8e038 bbe5e36a05 bc902f77bd bcd73a9a58 bcfca9bea5
bd08a595d2 bd336d794f bd768f6076 bdf6d8b4a5 be57ba4794 be60b6673f bebcfe21e8 bee0dc0cc6 beed1a29eb bf061f7f3c
bf36ee7061 bf6d4f3abe bf91f38afa bf920d5a7f bfd5686cc0 c014abd506 c0958a3a73 c0fb350d40 c10c693aa7 c1102f00ff
c12235a5ee c168fa4160 c183a41bd9 c191368d47 c192e102aa c1aa7eac44 c1d3d3763c c1e8822cdf c2243563eb c2632ab07b
c2de6cbd25 c336a2efe3 c33a492d7d c33afa1268 c37d15a322 c3874c1e88 c3d2bd5ca4 c3db1c6b0c c455db3321 c468e25dbe
c47c63e3c9 c4a730bd0f c4b40806c7 c522ad3521 c5d3316897 c5e8c4b8e2 c67a29ad9d c7003bd0e7 c709fd8c98 c70b825ef2
c77f552172 c7860c2d4d c78793cd96 c7d2488e28 c80d8bfead c857edc89a c86d4756a9 c8e715d517 c93c9055d8 c973fb3632
c9d7caf7ce ca53a1cd7b ca978093c5 caf9a0282f cb56c009d1 cbc4e3763b cc2ba9b4d0 cc87aa5718 cca0ac3475 ccb16d8775
cce53dbd06 cdb3fca42d cdb625695f cdbfdffa84 cddcb28360 ce0b2db334 ce2f0183f3 ce714232a9 ce7502be78 cec1dd0eb7
cec568dc19 cec8cb919d ced9a3e382 cf0dfcddb1 cf0e3e2ea2 cf58cce656 cf5c4a0aac cf9211eb3b cfab48d95d cfb4f8a3b8
cfdc3883d0 d017dac191 d01da8f12e d01f33fecf d02138dd1c d0808c5515 d0a2c5e68f d0aef53a63 d0b6ec2db0 d0eb2c7994
d10a20d6ad d11a9a922a d148aed4dd d17a5702fd d1b4a20bd1 d1b9339873 d1fbf8bc18 d2080df891 d222a5f082 d2231917a5
d22a97d80c d270d9ca57 d2e7c0d738 d3570608df d3b9cf3ed4 d3f8a5f3dd d464d78385 d467e6ea52 d4d8b885a2 d4f5400b15
d5abd4881e d5f1b7c2d9 d65c41fa3d d66f7e5d0b d6d4b800df d6fd6d7bdd d702d64361 d707036310 d721458154 d72fca80ff
d7407242b2 d7467ab7c5 d7568b3324 d77404d42f d84998aa8b d85ae42ebf d89f4da45f d99c5db875 d9b438dd77 d9e9c1d6ea
da323149e3 da49c90385 da7727ffea da93b00ecb dad4c4b89f db0aed0f08 db29bba754 db4048bf93 db4390e639 db69e33020
dc06e5c21e dc1b1d10f5 dc6148d798 dc7da0231a dd78afdd78 ddb0351f46 dde110d7ba de116ee82b de2ef825cb de630a82dc
de805b8e15 deba583721 debee892f9 deda896d1e df8735a3b7 dfe8232dc2 e04f9a69cd e05720a18a e0bb5f926e e0c46aefb2
e0c566a2d1 e11423cbbe e115013d7c e137179c28 e15a70786b e162d30f52 e16a2859b1 e16cfe0b13 e17775b432 e1cb80eb49
e21fe25814 e2eda4ac60 e3090fe904 e375083137 e3cd607303 e3f1293113 e48a350479 e4a2674677 e4adda810e e537e3e355
e5775deb9f e598796a43 e609d31ec5 e621d404ea e73f122c86 e75fceb8ae e77847d4b3 e778a0cd25 e7ac8c7099 e7c0b61345
e7c610a726 e7d7b26509 e7dc70ce31 e7de508703 e7e1016613 e7fe6b5de3 e81b52b0b1 e8331a873a e84fc52882 e864f1f48c
e8b22e4c16 e933af2268 e95f292113 e9628add40 e99c2d7eaa eac6ac4253 eadc91944b eae1be2501 eb18bdf3c5 eb4750ad35
eb69aaea00 eb8f0fed85 eb9b753a9c ebae2a1293 ebb0fb3454 ebb4a36c57 ebc9630b2f ebf70d8504 ec38549c4a ec66fea388
ecbea1f5d4 ed07184a83 ed72e7687f ed984c7e30 edd26a2738 ede1734ee3 ee29a8dd4c ee6c25c7e4 eea4253cb5 ef47b0de56
ef9f58b6d1 efa6d09d9f eff76cb2a1 efffb8b0d4 f002fe5a1c f00c57735d f050c1ccce f06c55e933 f0914d2d06 f0acdbff83
f0c654ef83 f0fe3f1c08 f12c44f38d f145eab539 f17303b409 f1889bff77 f1bfbfb041 f21ebf5a12 f2473329a8 f24b158036
f28565b75f f2a5ec7699 f2baac664b f2c336d655 f3869eaf31 f3db3a3491 f3e4e24a7b f475de9434 f47f34e292 f4a7b11280
f4b2c736df f512875097 f5d622657a f5f1beb8f5 f5f9b1c971 f608cae4d8 f6390c263c f64f09d180 f6c569124c f6cc8b633c
f6f70aed69 f792de8c42 f806481a1e f83a0c29cb f8555449ec f85afde520 f895d2c535 f97d582bad f99675077f f9af954a74
f9dc2af40d fa02be6fd1 faefa4071f faf7ccbdb3 fb2d872f02 fb82e465b3 fbbbb792e3 fbfdd68daa fc5cd23675 fc73238481
fcda791ad2 fd60e3336e fd989cb994 fd9a10610a fde7298e99 fe660c271d feb07cbdb4 fef655cbc4 ff782fbd1a ffb5f21680
""".split())


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t).strip().lower()


def words(t: str) -> frozenset:
    return frozenset(w for w in norm(t).split() if len(w) > 2)


def close_to(t: str, others: list[frozenset]) -> bool:
    w = words(t)
    return bool(w) and any(len(w & o) / max(1, len(w | o)) >= CLOSE for o in others)


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j + 1:k].strip()
        k += 1
    return None


def usable(t: str) -> bool:
    return 15 <= len(t) <= 1200 and "[asy]" not in t and "```" not in t


def math_checks(lang: str, answer: str) -> list[dict]:
    m = {"type": "math", "answer": answer}
    if lang == "fr":
        m["decimal_comma"] = True
    return [m]


def build(rows: list[dict], test_en: list[str], alpaca: list[dict], oasst: list[dict]) -> dict:
    sys.path.insert(0, str(SRC / "harness"))
    from _checks import make_language_checker
    lang_of = make_language_checker()
    held = {norm(q) for q in test_en}
    near = [words(q) for q in test_en]
    stats = {"rows": len(rows), "no_answer": 0, "in_or_close_to_math500": 0, "not_translated": 0, "not_usable": 0}
    kept = []
    for i, r in enumerate(rows):
        fr, en = html.unescape(str(r["translated"])).strip(), str(r["problem"]).strip()   # the translations hold &#39; for apostrophes
        answer = last_boxed(str(r["solution"]))
        level = int(re.sub(r"\D", "", str(r["level"])) or 0)
        if not answer or not level:
            stats["no_answer"] += 1
        elif norm(en) in held or close_to(en, near):
            stats["in_or_close_to_math500"] += 1
        elif not usable(fr) or not usable(en):
            stats["not_usable"] += 1
        elif norm(fr) == norm(en) or not lang_of(fr, "fr")[2] or lang_of(fr, "en")[2]:
            stats["not_translated"] += 1
        else:
            kept.append({"index": i, "fr": fr, "en": en, "answer": answer, "level": level, "type": str(r["type"])})
    stats["kept"] = len(kept)
    rng = random.Random(SEED)
    rng.shuffle(kept)
    hard = [p for p in kept if p["level"] >= 3][:N["hard"]]
    easy = [p for p in kept if p["level"] <= 2][:N["easy"]]
    taken = {p["index"] for p in hard + easy}
    direct = [p for p in kept if p["level"] <= 3 and p["index"] not in taken][:N["direct"]]
    items = []
    for name, group, extra in (("hard", hard, {}), ("easy", easy, {}), ("direct", direct, {"chat_template_kwargs": NO_THINKING})):
        for p in group:
            for lang, text, inst in (("fr", p["fr"], FR_MATH), ("en", p["en"], EN_MATH)):
                items.append({"id": f"{lang}_math_{name}4_{p['index']:04d}", "lang": lang, "category": f"{lang}_math_{name}",
                              "pair": f"{name}4_{p['index']:04d}", "level": p["level"], "subject": p["type"],
                              "prompt": text + "\n" + inst, **extra, "checks": math_checks(lang, p["answer"])})
    missing = lambda v: v is None or v != v
    new = lambda t: hashlib.sha1(norm(t).encode()).hexdigest()[:10] not in EARLIER_GENERAL
    general = {"fr": sorted({r["instruction"].strip() for r in alpaca if not (r.get("input") or "").strip()
                             and 15 <= len(r["instruction"].strip()) <= 600 and "```" not in r["instruction"]
                             and new(r["instruction"].strip())}),
               "en": sorted({r["text"].strip() for r in oasst if r["lang"] == "en" and r["role"] == "prompter"
                             and missing(r["parent_id"]) and 15 <= len(r["text"].strip()) <= 600 and "```" not in r["text"]
                             and new(r["text"].strip())})}
    for lang in ("fr", "en"):
        rng.shuffle(general[lang])
        for i, t in enumerate(general[lang][:N["general"]]):
            items.append({"id": f"{lang}_general4_{i:03d}", "lang": lang, "category": f"{lang}_general", "prompt": t,
                          "checks": [{"type": "language", "lang": lang, "part": "answer"}]})
    counts = {}
    for it in items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
    want = {f"{l}_math_{n}": N[n] for l in ("fr", "en") for n in ("hard", "easy", "direct")} | {f"{l}_general": N["general"] for l in ("fr", "en")}
    assert counts == want, f"Not enough items: {counts}"
    prompts = [it["prompt"] for it in items]
    assert len(prompts) == len(set(prompts)), "A practice prompt appears twice."
    assert not any(norm(p.rsplit("\n", 1)[0]) in held for p in prompts), "A practice problem is in MATH-500."
    levels = {}
    for it in items:
        if it["category"] == "fr_math_hard":
            levels[it["level"]] = levels.get(it["level"], 0) + 1
    return {
        "_note": "Practice set for Qwen3.5-2B, for `wsp score --practice`. Math problems of competition style (the train "
                 "split of MATH, with a French translation of each statement), each in a pair: the French and the "
                 "English version share the field \"pair\" (and the number at the end of their ids), so that the two "
                 "languages can be compared problem by problem; \"level\" (1 to 5) and \"subject\" are those of the "
                 "source. fr_math_hard and en_math_hard: 400 problems of levels 3 to 5. fr_math_easy and en_math_easy: "
                 "100 problems of levels 1 and 2. fr_math_direct and en_math_direct: 100 other problems of levels 1 to "
                 "3, answered with thinking disabled (each item carries \"chat_template_kwargs\": {\"enable_thinking\": "
                 "false}). Every math item checks the answer only: the last \\boxed{} of the response against the "
                 "reference (on French prompts, a number written 26,00 or 70 000 is accepted). The language of the "
                 "final answer is not part of these checks: the final evaluation measures it separately. fr_general "
                 "and en_general are general questions (not in pairs), which check the language of the final answer "
                 "(check \"language\" with \"part\": \"answer\"; a response whose reasoning was never closed has no final "
                 "answer and fails). The math problems are not in the practice sets of the earlier sessions, which "
                 "held word problems of another kind, nor are the general questions. The source covers three subjects "
                 "(algebra, counting and probability, geometry). The French statements are translations; a translation may "
                 "differ from its original in places. The final evaluation uses other problems of these kinds, some "
                 "harder. Sources: appier-ai-research/MATH-multilingual-train, "
                 "jpacifico/French-Alpaca-dataset-Instruct-110K, OpenAssistant/oasst1.",
        "_build": {"set": 4, **stats, "counts": counts, "levels_of_the_hard_problems": dict(sorted(levels.items()))},
        "items": items}


def main(out: Path) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    dl = lambda repo, f, rev: hf_hub_download(repo, f, repo_type="dataset", revision=rev)
    rows = pd.read_parquet(dl("appier-ai-research/MATH-multilingual-train", "data/fr-00000-of-00001.parquet",
                              "1bb06c0a")).to_dict("records")
    with open(dl("bezir/MATH-500-multilingual", "english.jsonl", "9995ae407174c44829b7bd8935f2c9a78be0624a"), encoding="utf-8") as f:
        test_en = [json.loads(line)["problem"] for line in f if line.strip()]
    assert len(test_en) == 500
    with open(dl("jpacifico/French-Alpaca-dataset-Instruct-110K", "Acquiesce_data_110k_instructions.json",
                 "e153ef14ea6837d3b07a802bc15113a14f8f71eb"), encoding="utf-8") as f:
        alpaca = json.load(f)
    oasst = pd.read_parquet(dl("OpenAssistant/oasst1", "data/train-00000-of-00001-b42a775f407cee45.parquet",
                               "fdf72ae0827c1cda404aff25b6603abec9e3399b"),
                            columns=["text", "lang", "role", "parent_id"]).to_dict("records")
    practice = build(rows, test_en, alpaca, oasst)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(practice, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(practice['items'])} items written to {out}: {practice['_build']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
