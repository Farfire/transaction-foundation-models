# Round 3: compiled results

## Trees (protocol 1M / val 500k / tests 100k and 2.44M)

| variante | AP val (500k) | AP 100k | AP 2.44M | Δ100k vs 0.2433 | Δ2.44M vs 0.2451 | top100 | top2442 | IC95 AP100k | arbres |
|---|---|---|---|---|---|---|---|---|---|
| A_S0_raw_cat_native | 0.0051 | 0.0110 | 0.0445 | -0.2323 | -0.2006 | 1 | 135 | [0.0053, 0.0327] | 300 |
| A_S0_raw_xgb_ordinal | 0.0740 | 0.1081 | 0.1239 | -0.1352 | -0.1212 | 21 | 617 | [0.0724, 0.1738] | 30 |
| A_S1_raw_emb_cat_native | 0.0067 | 0.0110 | 0.0340 | -0.2323 | -0.2111 | 2 | 144 | [0.0077, 0.0204] | 100 |
| A_S1_raw_emb_xgb_ordinal | 0.0822 | 0.0698 | 0.1003 | -0.1735 | -0.1448 | 8 | 307 | [0.045, 0.1119] | 3 |
| A_S2_all_cat_native | 0.0247 | 0.0420 | 0.0535 | -0.2013 | -0.1916 | 8 | 225 | [0.0259, 0.0767] | 100 |
| A_S2_all_xgb_ordinal | 0.0846 | 0.0939 | 0.1034 | -0.1494 | -0.1417 | 19 | 413 | [0.0586, 0.1609] | 300 |
| B_S0_raw_cat_ordinal | 0.0143 | 0.0222 | 0.0529 | -0.2211 | -0.1922 | 8 | 273 | [0.0102, 0.0458] | 300 |
| B_S0_raw_xgb_native | 0.0123 | 0.0179 | 0.0561 | -0.2254 | -0.1890 | 4 | 173 | [0.0117, 0.0326] | 30 |
| B_S1_raw_emb_cat_ordinal | 0.0433 | 0.0566 | 0.0881 | -0.1867 | -0.1570 | 14 | 423 | [0.0373, 0.0893] | 100 |
| B_S1_raw_emb_xgb_native | 0.0010 | 0.0016 | 0.0062 | -0.2417 | -0.2389 | 1 | 94 | [0.0012, 0.0028] | 3 |
| C_S1_plus_card_xgb | 0.0283 | 0.0554 | 0.0736 | -0.1879 | -0.1715 | 11 | 296 | [0.0295, 0.0955] | 300 |
| C_S1_plus_user_xgb | 0.0364 | 0.0458 | 0.0735 | -0.1975 | -0.1716 | 10 | 307 | [0.0237, 0.0837] | 300 |
| C_S2_minus_card_xgb | 0.0237 | 0.0270 | 0.0483 | -0.2163 | -0.1968 | 7 | 200 | [0.0172, 0.0421] | 300 |
| D_S0_raw_errors_cat | 0.0056 | 0.0113 | 0.0453 | -0.2320 | -0.1998 | 1 | 136 | [0.0055, 0.0326] | 300 |
| D_S0_raw_errors_xgb | 0.0516 | 0.0754 | 0.0961 | -0.1679 | -0.1490 | 16 | 439 | [0.0505, 0.1215] | 30 |
| D_S2_all_errors_cat | 0.0262 | 0.0355 | 0.0533 | -0.2078 | -0.1918 | 8 | 230 | [0.0221, 0.0608] | 100 |
| D_S2_all_errors_xgb | 0.0277 | 0.0393 | 0.0578 | -0.2040 | -0.1873 | 6 | 246 | [0.0189, 0.0725] | 300 |
| E_S0_raw_noid_cat_native | 0.0064 | 0.0085 | 0.0345 | -0.2348 | -0.2106 | 2 | 100 | [0.0066, 0.015] | 300 |
| E_S0_raw_noid_xgb_ordinal | 0.1086 | 0.0978 | 0.1096 | -0.1455 | -0.1355 | 15 | 479 | [0.0648, 0.152] | 3 |
| E_S1_raw_emb_noid_cat_native | 0.0090 | 0.0115 | 0.0395 | -0.2318 | -0.2056 | 2 | 118 | [0.0088, 0.0159] | 300 |
| E_S1_raw_emb_noid_xgb_ordinal | 0.0608 | 0.0785 | 0.0768 | -0.1648 | -0.1683 | 10 | 217 | [0.0548, 0.1241] | 3 |
| F_T0_tokens_cat_native | 0.2319 | 0.2112 | 0.3053 | -0.0321 | 0.0602 | 34 | 936 | [0.1357, 0.2978] | 100 |
| F_T0_tokens_cat_ordinal | 0.0724 | 0.1308 | 0.1007 | -0.1125 | -0.1444 | 18 | 354 | [0.0955, 0.1809] | 30 |
| F_T0_tokens_xgb_ordinal | 0.0851 | 0.1528 | 0.1247 | -0.0905 | -0.1204 | 17 | 429 | [0.1115, 0.2067] | 100 |
| F_T1_tokens_emb_cat_native | 0.2188 | 0.1903 | 0.2826 | -0.0530 | 0.0375 | 33 | 933 | [0.1249, 0.2808] | 100 |
| F_T1_tokens_emb_cat_ordinal | 0.0679 | 0.1146 | 0.0949 | -0.1287 | -0.1502 | 19 | 381 | [0.0797, 0.1761] | 30 |
| F_T1_tokens_emb_xgb_ordinal | 0.0955 | 0.1200 | 0.1334 | -0.1233 | -0.1117 | 21 | 550 | [0.0846, 0.183] | 3 |
| F_T2_tokens_all_cat_native | 0.1372 | 0.1306 | 0.1953 | -0.1127 | -0.0498 | 26 | 669 | [0.088, 0.2059] | 300 |
| F_T2_tokens_all_cat_ordinal | 0.1204 | 0.1139 | 0.1346 | -0.1294 | -0.1105 | 20 | 510 | [0.0819, 0.1597] | 300 |
| F_T2_tokens_all_xgb_ordinal | 0.1095 | 0.1019 | 0.1315 | -0.1414 | -0.1136 | 13 | 477 | [0.0762, 0.1496] | 100 |
| G_S0_raw_cat_defaults_native | 0.0070 | 0.0078 | 0.0453 | -0.2355 | -0.1998 | 3 | 149 | [0.0039, 0.0255] | 1000 |
| G_S0_raw_cat_defaults_ordinal | 0.0223 | 0.0225 | 0.0722 | -0.2208 | -0.1729 | 8 | 315 | [0.0134, 0.0459] | 1000 |
| G_S0_raw_xgb_nvidia_params | 0.0607 | 0.0799 | 0.1057 | -0.1634 | -0.1394 | 6 | 317 | [0.0592, 0.1116] | 400 |
| G_S1_raw_emb_cat_defaults_native | 0.0144 | 0.0178 | 0.0581 | -0.2255 | -0.1870 | 2 | 194 | [0.011, 0.0359] | 1000 |
| G_S1_raw_emb_cat_defaults_ordinal | 0.0525 | 0.0634 | 0.1161 | -0.1799 | -0.1290 | 14 | 418 | [0.0381, 0.1097] | 1000 |
| G_S1_raw_emb_xgb_nvidia_params | 0.1029 | 0.1404 | 0.1526 | -0.1029 | -0.0925 | 18 | 501 | [0.1021, 0.1986] | 400 |
| G_T0_tokens_cat_defaults_native | 0.0433 | 0.0301 | 0.0845 | -0.2132 | -0.1606 | 6 | 283 | [0.0196, 0.0522] | 1000 |
| G_T0_tokens_cat_defaults_ordinal | 0.0166 | 0.0161 | 0.0672 | -0.2272 | -0.1779 | 7 | 257 | [0.0072, 0.0408] | 1000 |
| G_T0_tokens_xgb_nvidia_params | 0.0494 | 0.0636 | 0.1044 | -0.1797 | -0.1407 | 6 | 224 | [0.0441, 0.0869] | 400 |
| G_T1_tokens_emb_cat_defaults_native | 0.0458 | 0.0346 | 0.0920 | -0.2087 | -0.1531 | 6 | 306 | [0.0221, 0.0672] | 1000 |
| G_T1_tokens_emb_cat_defaults_ordinal | 0.0158 | 0.0207 | 0.0579 | -0.2226 | -0.1872 | 5 | 233 | [0.0117, 0.044] | 1000 |
| G_T1_tokens_emb_xgb_nvidia_params | 0.0560 | 0.0684 | 0.1067 | -0.1749 | -0.1384 | 5 | 269 | [0.0511, 0.0952] | 400 |
| G_T2_tokens_all_cat_defaults_native | 0.0763 | 0.0964 | 0.1209 | -0.1469 | -0.1242 | 13 | 451 | [0.0529, 0.1524] | 1000 |
| G_T2_tokens_all_cat_defaults_ordinal | 0.0544 | 0.0537 | 0.0964 | -0.1896 | -0.1487 | 10 | 350 | [0.0328, 0.0904] | 1000 |
| G_T2_tokens_all_xgb_nvidia_params | 0.0465 | 0.0428 | 0.0719 | -0.2005 | -0.1732 | 2 | 181 | [0.0318, 0.0631] | 400 |
| H_T0_plus_history_cat | 0.0849 | 0.0808 | 0.1293 | -0.1625 | -0.1158 | 18 | 506 | [0.0583, 0.1291] | 300 |
| H_T0_plus_history_xgb | 0.1070 | 0.0969 | 0.1268 | -0.1464 | -0.1183 | 13 | 462 | [0.0729, 0.1453] | 100 |
| H_T1_plus_card_cat | 0.1002 | 0.0773 | 0.1701 | -0.1660 | -0.0750 | 12 | 523 | [0.0531, 0.1225] | 300 |
| H_T1_plus_card_xgb | 0.0983 | 0.1657 | 0.1446 | -0.0776 | -0.1005 | 22 | 539 | [0.11, 0.2486] | 100 |
| H_T1_plus_merchant_cat | 0.0705 | 0.0574 | 0.1313 | -0.1859 | -0.1138 | 9 | 431 | [0.0409, 0.0899] | 300 |
| H_T1_plus_merchant_xgb | 0.1034 | 0.1556 | 0.1535 | -0.0877 | -0.0916 | 22 | 546 | [0.1189, 0.217] | 100 |
| H_T1_plus_novelty_cat | 0.1119 | 0.0915 | 0.1582 | -0.1518 | -0.0869 | 17 | 522 | [0.0642, 0.1484] | 300 |
| H_T1_plus_novelty_xgb | 0.1252 | 0.1797 | 0.1394 | -0.0636 | -0.1057 | 25 | 508 | [0.1321, 0.2402] | 100 |
| H_T1_plus_rates_cat | 0.1157 | 0.0913 | 0.1853 | -0.1520 | -0.0598 | 14 | 577 | [0.0592, 0.1394] | 300 |
| H_T1_plus_rates_xgb | 0.0533 | 0.0786 | 0.0905 | -0.1647 | -0.1546 | 13 | 323 | [0.0556, 0.1116] | 100 |
| H_T1_plus_user_cat | 0.0617 | 0.0478 | 0.1146 | -0.1955 | -0.1305 | 9 | 367 | [0.0324, 0.0736] | 300 |
| H_T1_plus_user_xgb | 0.0809 | 0.1478 | 0.1298 | -0.0955 | -0.1153 | 24 | 489 | [0.1073, 0.2153] | 100 |
| H_T2_minus_card_cat | 0.1218 | 0.1064 | 0.1788 | -0.1369 | -0.0663 | 20 | 648 | [0.0726, 0.1608] | 300 |
| H_T2_minus_card_xgb | 0.0828 | 0.0896 | 0.1166 | -0.1537 | -0.1285 | 11 | 453 | [0.0622, 0.129] | 100 |
| H_T2_minus_merchant_cat | 0.1334 | 0.1273 | 0.1870 | -0.1160 | -0.0581 | 24 | 644 | [0.0862, 0.2018] | 300 |
| H_T2_minus_merchant_xgb | 0.1115 | 0.1040 | 0.1300 | -0.1393 | -0.1151 | 12 | 501 | [0.0758, 0.1587] | 100 |
| H_T2_minus_novelty_cat | 0.0499 | 0.0449 | 0.1022 | -0.1984 | -0.1429 | 7 | 344 | [0.0301, 0.0737] | 300 |
| H_T2_minus_novelty_xgb | 0.0618 | 0.0703 | 0.0917 | -0.1730 | -0.1534 | 10 | 389 | [0.0506, 0.1045] | 100 |
| H_T2_minus_rates_cat | 0.1368 | 0.1303 | 0.1818 | -0.1130 | -0.0633 | 25 | 621 | [0.0873, 0.2004] | 300 |
| H_T2_minus_rates_xgb | 0.2359 | 0.2830 | 0.2291 | 0.0397 | -0.0160 | 34 | 733 | [0.2064, 0.3801] | 100 |
| H_T2_minus_user_cat | 0.0862 | 0.0800 | 0.1291 | -0.1633 | -0.1160 | 17 | 480 | [0.0558, 0.1229] | 300 |
| H_T2_minus_user_xgb | 0.0990 | 0.0855 | 0.1164 | -0.1578 | -0.1287 | 10 | 444 | [0.0622, 0.1198] | 100 |


## Sequences and small models (pilot protocol 35k / 25k / 100k)

| variante | XGB AP val | XGB AP 100k | Δ vs 0.25706 | XGB top100 | XGB IC95 | Cat AP val | Cat AP 100k | Δ vs 0.27314 | Cat top100 | Cat IC95 | XGB 2.44M | Cat 2.44M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fields_only | 0.0934 | 0.1703 | -0.0867 | 23 | [0.1281, 0.2355] | 0.1120 | 0.0738 | -0.1993 | 19 | [0.0447, 0.1318] | not measured | not measured |
| fm_causal | 0.0861 | 0.0731 | -0.1840 | 9 | [0.0543, 0.0971] | 0.4592 | 0.1614 | -0.1117 | 29 | [0.1064, 0.2386] | not measured | not measured |
| fm_coles | 0.1763 | 0.1341 | -0.1230 | 23 | [0.0985, 0.1867] | 0.2747 | 0.1766 | -0.0965 | 27 | [0.1382, 0.2385] | 0.1536 | 0.1909 |
| fm_gemma_local | 0.4053 | 0.3158 | 0.0588 | 38 | [0.2429, 0.415] | 0.4973 | 0.3097 | 0.0366 | 36 | [0.2305, 0.4116] | not measured | not measured |
| fm_gru | 0.3751 | 0.2632 | 0.0061 | 35 | [0.1818, 0.3359] | 0.4690 | 0.3438 | 0.0707 | 41 | [0.2675, 0.4437] | not measured | not measured |
| fm_gru | 0.3751 | 0.2632 | 0.0061 | 35 | [0.1821, 0.356] | 0.4690 | 0.3438 | 0.0707 | 41 | [0.2696, 0.4404] | 0.3636 | 0.4178 |
| fm_gru_s1 | 0.5270 | 0.3854 | 0.1283 | 33 | [0.2988, 0.4744] | 0.5464 | 0.2390 | -0.0341 | 37 | [0.161, 0.3452] | 0.4415 | 0.3760 |
| fm_lfm_conv | 0.3191 | 0.2395 | -0.0175 | 32 | [0.1754, 0.3244] | 0.2846 | 0.1696 | -0.1036 | 19 | [0.1244, 0.235] | not measured | not measured |
| fm_mlm_event | 0.3175 | 0.2873 | 0.0303 | 39 | [0.2124, 0.3742] | 0.1742 | 0.1894 | -0.0837 | 22 | [0.1539, 0.2605] | not measured | not measured |
| fm_mlm_field | 0.2947 | 0.2490 | -0.0081 | 36 | [0.1884, 0.3218] | 0.1468 | 0.1092 | -0.1639 | 8 | [0.088, 0.1367] | not measured | not measured |
| fm_pragma_hier | 0.1702 | 0.1749 | -0.0822 | 21 | [0.1337, 0.2381] | 0.0017 | 0.0027 | -0.2705 | 1 | [0.0021, 0.0034] | not measured | not measured |
| fm_pragma_mask | 0.2257 | 0.1930 | -0.0640 | 24 | [0.1462, 0.2594] | 0.1306 | 0.1949 | -0.0782 | 25 | [0.1449, 0.2699] | not measured | not measured |
| fm_pragma_time | 0.0691 | 0.1027 | -0.1544 | 10 | [0.0805, 0.1293] | 0.1758 | 0.1749 | -0.0983 | 20 | [0.132, 0.2479] | not measured | not measured |
| fm_typed | 0.1368 | 0.1837 | -0.0733 | 26 | [0.1184, 0.2592] | 0.1271 | 0.0602 | -0.2130 | 4 | [0.0426, 0.0912] | not measured | not measured |
| gru_card16 | 0.2040 | 0.1450 | -0.1121 | 12 | [0.1059, 0.1976] | 0.1501 | 0.1663 | -0.1069 | 19 | [0.1155, 0.2326] | 0.1143 | 0.1094 |
| gru_card16_merchant16 | 0.4043 | 0.2657 | 0.0087 | 35 | [0.1956, 0.3679] | 0.4547 | 0.3104 | 0.0373 | 38 | [0.2275, 0.4102] | 0.3663 | 0.4042 |
| gru_card16_user16_merchant16 | 0.3601 | 0.2440 | -0.0130 | 32 | [0.1837, 0.327] | 0.4155 | 0.2808 | 0.0077 | 41 | [0.2, 0.3751] | 0.3441 | 0.3564 |
| gru_merchant16 | 0.4268 | 0.2812 | 0.0241 | 36 | [0.199, 0.3711] | 0.5115 | 0.2990 | 0.0259 | 43 | [0.2288, 0.399] | 0.3838 | 0.3599 |
| gru_two_concat | 0.5076 | 0.2707 | 0.0137 | 35 | [0.1977, 0.366] | 0.4459 | 0.2449 | -0.0283 | 35 | [0.1754, 0.3405] | 0.3702 | 0.3200 |
| gru_two_cosine | 0.3862 | 0.1971 | -0.0600 | 25 | [0.1345, 0.2787] | 0.3139 | 0.1640 | -0.1091 | 24 | [0.118, 0.2343] | 0.2383 | 0.1989 |
| gru_two_diff | 0.3864 | 0.2449 | -0.0121 | 32 | [0.1856, 0.3193] | 0.3474 | 0.2514 | -0.0217 | 36 | [0.1888, 0.3346] | 0.3285 | 0.3256 |
| gru_user0_merchant0 | 0.0505 | 0.0500 | -0.2071 | 1 | [0.0398, 0.0634] | 0.0011 | 0.0017 | -0.2714 | 0 | [0.0013, 0.0021] | 0.0453 | 0.0015 |
| gru_user16 | 0.1198 | 0.1387 | -0.1183 | 23 | [0.1045, 0.1871] | 0.1478 | 0.1448 | -0.1284 | 17 | [0.0957, 0.2164] | 0.1113 | 0.1129 |
| gru_user16_merchant16_explicit | 0.3754 | 0.2448 | -0.0123 | 34 | [0.183, 0.3392] | 0.5107 | 0.3334 | 0.0602 | 39 | [0.2481, 0.434] | 0.3366 | 0.4126 |
| gru_user32_merchant32 | 0.3687 | 0.2712 | 0.0141 | 36 | [0.2012, 0.3605] | 0.5370 | 0.3433 | 0.0702 | 41 | [0.2732, 0.4511] | 0.3441 | 0.4208 |
| gru_user32w24h_merchant32w24h | 0.3611 | 0.2826 | 0.0256 | 33 | [0.2124, 0.3806] | 0.4352 | 0.2539 | -0.0192 | 36 | [0.1873, 0.3518] | 0.3174 | 0.3146 |
| gru_user32w30d_merchant32w30d | 0.5062 | 0.2322 | -0.0249 | 38 | [0.1618, 0.3111] | 0.4262 | 0.2316 | -0.0415 | 34 | [0.1699, 0.3104] | 0.3497 | 0.3267 |
| gru_user32w7d_merchant32w7d | 0.4509 | 0.2426 | -0.0144 | 35 | [0.1754, 0.3438] | 0.4691 | 0.2749 | 0.0018 | 42 | [0.2036, 0.3731] | 0.3410 | 0.3618 |
| gru_user4_merchant4 | 0.4867 | 0.2690 | 0.0119 | 32 | [0.1975, 0.3509] | 0.4316 | 0.2114 | -0.0618 | 33 | [0.1527, 0.3051] | 0.4136 | 0.3146 |
| gru_user8_merchant8 | 0.5027 | 0.3249 | 0.0678 | 40 | [0.2557, 0.4299] | 0.5025 | 0.2781 | 0.0049 | 38 | [0.204, 0.3711] | 0.4597 | 0.3899 |
| user16_merchant16 | 0.4203 | 0.2610 | 0.0039 | 34 | [0.2044, 0.3453] | 0.4967 | 0.2832 | 0.0100 | 40 | [0.2147, 0.3762] | not measured | not measured |


## adapt/causal.json
```json
{
 "model": "causal",
 "seed": 42,
 "frozen": {
  "logistic_probe": {
   "C": 1,
   "val": {
    "ap": 0.07135983936213378,
    "roc_auc": 0.8132320078032305,
    "alert_budget": 25,
    "fraud_caught": 3,
    "fraud_total": 22
   },
   "test": {
    "ap": 0.026886007444802705,
    "roc_auc": 0.8723121681998124,
    "alert_budget": 100,
    "fraud_caught": 9,
    "fraud_total": 112
   }
  },
  "linear_svm": {
   "C": 0.1,
   "val": {
    "ap": 0.06900945394190618,
    "roc_auc": 0.8188387599269175,
    "alert_budget": 25,
    "fraud_caught": 4,
    "fraud_total": 22
   },
   "test": {
    "ap": 0.03145836789069989,
    "roc_auc": 0.8819545748381044,
    "alert_budget": 100,
    "fraud_caught": 8,
    "fraud_total": 112
   }
  },
  "rbf_svm_nystroem": {
   "gamma": 0.001953125,
   "C": 0.1,
   "val": {
    "ap": 0.01331353847498652,
    "roc_auc": 0.8408453984961312,
    "alert_budget": 25,
    "fraud_caught": 0,
    "fraud_total": 22
   },
   "test": {
    "ap": 0.006282451708076635,
    "roc_auc": 0.8058502308299582,
    "alert_budget": 100,
    "fraud_caught": 0,
    "fraud_total": 112
   }
  }
 },
 "lora": {
  "trainable_parameters": 150017,
  "log": [
   {
    "rows_seen": 17536,
    "val_ap": 0.33603652528285743,
    "seconds": 398.4
   },
   {
    "rows_seen": 35000,
    "val_ap": 0.0922787006643877,
    "seconds": 821.5
   }
  ],
  "val": {
   "ap": 0.33603652528285743,
   "roc_auc": 0.9830396203204274,
   "alert_budget": 25,
   "fraud_caught": 7,
   "fraud_total": 22
  },
  "test": {
   "ap": 0.14410122285661928,
   "roc_auc": 0.9824545455195534,
   "alert_budget": 100,
   "fraud_caught": 22,
   "fraud_total": 112
  },
  "seconds": 1228.6
 },
 "full": {
  "trainable_parameters": 6152961,
  "log": [
   {
    "rows_seen": 17536,
    "val_ap": 0.5644273769954881,
    "seconds": 267.0
   },
   {
    "rows_seen": 35000,
    "val_ap": 0.34526049478348425,
    "seconds": 536.8
   }
  ],
  "val": {
   "ap": 0.5644273769954881,
   "roc_auc": 0.9735385320900575,
   "alert_budget": 25,
   "fraud_caught": 13,
   "fraud_total": 22
  },
  "test": {
   "ap": 0.2516641911347741,
   "roc_auc": 0.9719532304752752,
   "alert_budget": 100,
   "fraud_caught": 38,
   "fraud_total": 112
  },
  "seconds": 816.7
 }
}
```


## adapt/pragma_mask.json
```json
{
 "model": "pragma_mask",
 "seed": 42,
 "frozen": {
  "logistic_probe": {
   "C": 1,
   "val": {
    "ap": 0.06839716228388883,
    "roc_auc": 0.9550240575342666,
    "alert_budget": 25,
    "fraud_caught": 3,
    "fraud_total": 22
   },
   "test": {
    "ap": 0.05053071024330678,
    "roc_auc": 0.96850615546555,
    "alert_budget": 100,
    "fraud_caught": 9,
    "fraud_total": 112
   }
  },
  "linear_svm": {
   "C": 0.001,
   "val": {
    "ap": 0.18771343940534585,
    "roc_auc": 0.9759279074676624,
    "alert_budget": 25,
    "fraud_caught": 5,
    "fraud_total": 22
   },
   "test": {
    "ap": 0.11402811692142517,
    "roc_auc": 0.9859863582927164,
    "alert_budget": 100,
    "fraud_caught": 13,
    "fraud_total": 112
   }
  },
  "rbf_svm_nystroem": {
   "gamma": 0.001953125,
   "C": 0.1,
   "val": {
    "ap": 0.16473380766821447,
    "roc_auc": 0.9852561162914273,
    "alert_budget": 25,
    "fraud_caught": 7,
    "fraud_total": 22
   },
   "test": {
    "ap": 0.13916723094022146,
    "roc_auc": 0.992313980944372,
    "alert_budget": 100,
    "fraud_caught": 23,
    "fraud_total": 112
   }
  }
 },
 "lora": {
  "trainable_parameters": 150017,
  "log": [
   {
    "rows_seen": 17536,
    "val_ap": 0.42751077210637034,
    "seconds": 337.4
   },
   {
    "rows_seen": 35000,
    "val_ap": 0.1982640105966104,
    "seconds": 673.8
   }
  ],
  "val": {
   "ap": 0.42751077210637034,
   "roc_auc": 0.9920803033942597,
   "alert_budget": 25,
   "fraud_caught": 11,
   "fraud_total": 22
  },
  "test": {
   "ap": 0.21307511105611132,
   "roc_auc": 0.9899780611427657,
   "alert_budget": 100,
   "fraud_caught": 30,
   "fraud_total": 112
  },
  "seconds": 1060.5
 }
}
```


## tasks/transfer_tasks.json
```json
{
 "cohorts": {
  "train": 35000,
  "val": 25000,
  "test": 100000
 },
 "classes": 109,
 "merchant_to_mcc": {
  "merchants": 100343,
  "merchants_with_one_mcc": 99689,
  "max_mccs_per_merchant": 2,
  "note": "full IBM file, raw Merchant Name"
 },
 "categorisation": {
  "majority": {
   "accuracy": 0.11964,
   "macro_f1": 0.0019606564233129982,
   "rare_accuracy": 0.0,
   "rare_rows": 7870
  },
  "merchant_id_lookup": {
   "coverage": 0.99518,
   "accuracy_on_seen": 0.9996181595289294,
   "accuracy_all_unseen_wrong": 0.9948
  },
  "client_habit": {
   "accuracy": 0.2241,
   "macro_f1": 0.03648232510392648,
   "rare_accuracy": 0.0067344345616264295,
   "rare_rows": 7870
  },
  "user16_target_nomcc": {
   "accuracy": 0.22353,
   "macro_f1": 0.026520595723956094,
   "rare_accuracy": 0.0010165184243964421,
   "rare_rows": 7870,
   "C": 0.1
  },
  "fm_causal_nomcc_user16_target": {
   "accuracy": 0.2541,
   "macro_f1": 0.05741748321274039,
   "rare_accuracy": 0.030749682337992378,
   "rare_rows": 7870,
   "C": 0.1
  },
  "fm_pragma_mask_nomcc_nomerch_user16_target": {
   "accuracy": 0.30801,
   "macro_f1": 0.07282402913431381,
   "rare_accuracy": 0.04866581956797967,
   "rare_rows": 7870,
   "C": 0.1
  },
  "fm_pragma_mask_nomcc_user16_target": {
   "accuracy": 0.71811,
   "macro_f1": 0.2998635322930584,
   "rare_accuracy": 0.3374841168996188,
   "rare_rows": 7870,
   "C": 0.1
  }
 },
 "recommendation": {
  "popularity": {
   "hr@1": 0.11964,
   "hr@5": 0.46105,
   "hr@10": 0.68349,
   "ndcg@10": 0.36382592337206704
  },
  "client_habit": {
   "hr@1": 0.22378,
   "hr@5": 0.54719,
   "hr@10": 0.73471,
   "ndcg@10": 0.45205582557498264
  },
  "user16_history": {
   "hr@1": 0.20543,
   "hr@5": 0.54302,
   "hr@10": 0.728,
   "ndcg@10": 0.4388552645710719,
   "C": 0.1
  },
  "user16_history_plus_habit": {
   "hr@1": 0.22544,
   "hr@5": 0.58383,
   "hr@10": 0.75146,
   "ndcg@10": 0.4653412280773872
  },
  "fm_pragma_mask_next_user16_target": {
   "hr@1": 0.24664,
   "hr@5": 0.57981,
   "hr@10": 0.75343,
   "ndcg@10": 0.4750674257879587,
   "C": 0.01
  },
  "fm_pragma_mask_next_user16_target_plus_habit": {
   "hr@1": 0.25036,
   "hr@5": 0.5972,
   "hr@10": 0.76676,
   "ndcg@10": 0.4850820945510307
  }
 },
 "segmentation": {
  "rfm": {
   "clients": 1523,
   "ari_A_vs_B": 0.5850078969554916,
   "ari_A_centroids_on_B": 0.7935456297103628,
   "eta2_next_half_spend": 0.588795565589368,
   "eta2_next_half_fraud": 0.001972360887552522
  },
  "user16_target": {
   "clients": 1523,
   "ari_A_vs_B": 0.18556760613471787,
   "ari_A_centroids_on_B": 0.1975324475965002,
   "eta2_next_half_spend": 0.03010824848210415,
   "eta2_next_half_fraud": 0.0035089272839149135
  },
  "user16_target_rfm_same_clients": {
   "clients": 1523,
   "ari_A_vs_B": 0.5850078969554916,
   "ari_A_centroids_on_B": 0.7935456297103628,
   "eta2_next_half_spend": 0.588795565589368,
   "eta2_next_half_fraud": 0.001972360887552522
  },
  "fm_causal_user16_target": {
   "clients": 1523,
   "ari_A_vs_B": 0.427372044094787,
   "ari_A_centroids_on_B": 0.45464772035360196,
   "eta2_next_half_spend": 0.06254424302790564,
   "eta2_next_half_fraud": 0.007999959944787685
  },
  "fm_causal_user16_target_rfm_same_clients": {
   "clients": 1523,
   "ari_A_vs_B": 0.5850078969554916,
   "ari_A_centroids_on_B": 0.7935456297103628,
   "eta2_next_half_spend": 0.588795565589368,
   "eta2_next_half_fraud": 0.001972360887552522
  },
  "fm_mlm_event_user16_target": {
   "clients": 1523,
   "ari_A_vs_B": 0.43204704672465577,
   "ari_A_centroids_on_B": 0.4815435064263671,
   "eta2_next_half_spend": 0.04633622837450339,
   "eta2_next_half_fraud": 0.009595027766070395
  },
  "fm_mlm_event_user16_target_rfm_same_clients": {
   "clients": 1523,
   "ari_A_vs_B": 0.5850078969554916,
   "ari_A_centroids_on_B": 0.7935456297103628,
   "eta2_next_half_spend": 0.588795565589368,
   "eta2_next_half_fraud": 0.001972360887552522
  },
  "fm_mlm_field_user16_target": {
   "clients": 1523,
   "ari_A_vs_B": 0.6733374772230197,
   "ari_A_centroids_on_B": 0.7786459508163988,
   "eta2_next_half_spend": 0.033856585087077215,
   "eta2_next_half_fraud": 0.0104780275514959
  },
  "fm_mlm_field_user16_target_rfm_same_clients": {
   "clients": 1523,
   "ari_A_vs_B": 0.5850078969554916,
   "ari_A_centroids_on_B": 0.7935456297103628,
   "eta2_next_half_spend": 0.588795565589368,
   "eta2_next_half_fraud": 0.001972360887552522
  },
  "fm_pragma_mask_user16_target": {
   "clients": 1523,
   "ari_A_vs_B": 0.6085068162179121,
   "ari_A_centroids_on_B": 0.7125106043445529,
   "eta2_next_half_spend": 0.05354931883505188,
   "eta2_next_half_fraud": 0.008041947553545752
  },
  "fm_pragma_mask_user16_target_rfm_same_clients": {
   "clients": 1523,
   "ari_A_vs_B": 0.5850078969554916,
   "ari_A_centroids_on_B": 0.7935456297103628,
   "eta2_next_half_spend": 0.588795565589368,
   "eta2_next_half_fraud": 0.001972360887552522
  },
  "split_date": "2019-06-27",
  "missing_label": "no external client label in the IBM card file; the Kaggle release (ealtman2019/credit-card-transactions) ships sd254_users.csv (age, income, FICO) which would give a supervised check"
 }
}
```


## berka/credit_risk.json
```json
{
 "dataset": {
  "source": "PKDD'99 Berka data_berka.zip (archive.org copy of sorry.vse.cz)",
  "transactions": 1056320,
  "accounts": 4500,
  "loans": 682,
  "bad_loans": 76,
  "loan_dates": [
   "1993-07-05",
   "1998-12-08"
  ],
  "split_dates": [
   "1997-06-13",
   "1998-01-27"
  ],
  "corpus_events": 919458
 },
 "split_positives": [
  55,
  18,
  3
 ],
 "methods": {
  "aggregates_logistic": {
   "C": 1,
   "val": {
    "ap": 0.8892425810904071,
    "roc_auc": 0.96045197740113,
    "ap_ci95": [
     0.755778995478607,
     0.9821631493506493
    ],
    "rows": 136,
    "positives": 18
   },
   "test": {
    "ap": 1.0,
    "roc_auc": 1.0,
    "ap_ci95": [
     1.0,
     1.0
    ],
    "rows": 137,
    "positives": 3
   },
   "cv": {
    "cv_ap_mean": 0.653977146518897,
    "cv_ap_std": 0.10238526071532948,
    "cv_roc_mean": 0.8703736169444067,
    "folds": 25,
    "positive_rate": 0.11143695014662756
   }
  },
  "causal_embedding_logistic": {
   "C": 0.01,
   "val": {
    "ap": 0.7559077992209525,
    "roc_auc": 0.8898305084745762,
    "ap_ci95": [
     0.545437570458719,
     0.9372875801299155
    ],
    "rows": 136,
    "positives": 18
   },
   "test": {
    "ap": 0.19027777777777777,
    "roc_auc": 0.7885572139303483,
    "ap_ci95": [
     0.01282051282051282,
     0.6638095238095221
    ],
    "rows": 137,
    "positives": 3
   },
   "cv": {
    "cv_ap_mean": 0.5918293124296649,
    "cv_ap_std": 0.1344368987382103,
    "cv_roc_mean": 0.8524999322585016,
    "folds": 25,
    "positive_rate": 0.11143695014662756
   }
  },
  "causal_aggregates_plus_embedding": {
   "C": 0.1,
   "val": {
    "ap": 0.871605321966519,
    "roc_auc": 0.9430320150659134,
    "ap_ci95": [
     0.7181891087084324,
     0.9717867295243455
    ],
    "rows": 136,
    "positives": 18
   },
   "test": {
    "ap": 0.5263157894736842,
    "roc_auc": 0.9079601990049752,
    "ap_ci95": [
     0.02702702702702703,
     1.0
    ],
    "rows": 137,
    "positives": 3
   },
   "cv": {
    "cv_ap_mean": 0.652438501130118,
    "cv_ap_std": 0.12453751659576041,
    "cv_roc_mean": 0.8851975342094566,
    "folds": 25,
    "positive_rate": 0.11143695014662756
   }
  },
  "pragma_hier_embedding_logistic": {
   "C": 0.01,
   "val": {
    "ap": 0.5584943748477436,
    "roc_auc": 0.8177966101694916,
    "ap_ci95": [
     0.36185286398183714,
     0.7630411885769209
    ],
    "rows": 136,
    "positives": 18
   },
   "test": {
    "ap": 0.13534858387799564,
    "roc_auc": 0.845771144278607,
    "ap_ci95": [
     0.020695153061224488,
     0.41887696403918206
    ],
    "rows": 137,
    "positives": 3
   },
   "cv": {
    "cv_ap_mean": 0.49960992121400094,
    "cv_ap_std": 0.09380302584063459,
    "cv_roc_mean": 0.8183046786794922,
    "folds": 25,
    "positive_rate": 0.11143695014662756
   }
  },
  "pragma_hier_aggregates_plus_embedding": {
   "C": 0.01,
   "val": {
    "ap": 0.7384170374894957,
    "roc_auc": 0.9016007532956685,
    "ap_ci95": [
     0.5433987793178133,
     0.8940531175287418
    ],
    "rows": 136,
    "positives": 18
   },
   "test": {
    "ap": 0.7254901960784313,
    "roc_auc": 0.9651741293532339,
    "ap_ci95": [
     0.06666666666666667,
     1.0
    ],
    "rows": 137,
    "positives": 3
   },
   "cv": {
    "cv_ap_mean": 0.6221843889269463,
    "cv_ap_std": 0.09486512599287633,
    "cv_roc_mean": 0.8558543783588491,
    "folds": 25,
    "positive_rate": 0.11143695014662756
   }
  },
  "coles_embedding_logistic": {
   "C": 0.001,
   "val": {
    "ap": 0.7368733124126261,
    "roc_auc": 0.85075329566855,
    "ap_ci95": [
     0.529685968513189,
     0.9087834926938485
    ],
    "rows": 136,
    "positives": 18
   },
   "test": {
    "ap": 0.05396825396825397,
    "roc_auc": 0.746268656716418,
    "ap_ci95": [
     0.02127659574468085,
     0.16036662581699343
    ],
    "rows": 137,
    "positives": 3
   },
   "cv": {
    "cv_ap_mean": 0.5788040043501437,
    "cv_ap_std": 0.12081474431631484,
    "cv_roc_mean": 0.8644217359888,
    "folds": 25,
    "positive_rate": 0.11143695014662756
   }
  },
  "coles_aggregates_plus_embedding": {
   "C": 0.01,
   "val": {
    "ap": 0.7990689968884694,
    "roc_auc": 0.903954802259887,
    "ap_ci95": [
     0.5869101329787226,
     0.9470525030525031
    ],
    "rows": 136,
    "positives": 18
   },
   "test": {
    "ap": 0.18681917211328974,
    "roc_auc": 0.8980099502487562,
    "ap_ci95": [
     0.03125,
     0.6657142857142857
    ],
    "rows": 137,
    "positives": 3
   },
   "cv": {
    "cv_ap_mean": 0.6631728183108422,
    "cv_ap_std": 0.10217038757224757,
    "cv_roc_mean": 0.8870127128212075,
    "folds": 25,
    "positive_rate": 0.11143695014662756
   }
  }
 },
 "aggregate_features": [
  "loan_amount",
  "duration",
  "payments",
  "n",
  "bal_mean_90",
  "bal_min_90",
  "bal_std_90",
  "in_90",
  "out_90",
  "neg_90",
  "sanction_90",
  "bal_mean_180",
  "bal_min_180",
  "bal_std_180",
  "in_180",
  "out_180",
  "neg_180",
  "sanction_180",
  "bal_mean_10000",
  "bal_min_10000",
  "bal_std_10000",
  "in_10000",
  "out_10000",
  "neg_10000",
  "sanction_10000",
  "last_balance",
  "age_days"
 ],
 "seconds": 767.6,
 "seed": 42
}
```


## catboost_hypotheses.json
```json
{
 "H1_random_split_raw_cat_default": {
  "ap": 0.8417466219252373,
  "roc_auc": 0.9937799471025216,
  "best_f1": 0.8465011286681715,
  "precision_at_100": 1.0,
  "rows": 400000,
  "frauds": 479
 },
 "H1_random_split_raw_xgb_default": {
  "ap": 0.5567305227287802,
  "roc_auc": 0.9640061823720754,
  "best_f1": 0.648870636550308,
  "precision_at_100": 0.83,
  "rows": 400000,
  "frauds": 479
 },
 "H1_random_split_raw_errors_cat_default": {
  "ap": 0.8400352732480408,
  "roc_auc": 0.9936480145830582,
  "best_f1": 0.8492520138089757,
  "precision_at_100": 1.0,
  "rows": 400000,
  "frauds": 479
 },
 "H1_random_split_raw_errors_xgb_default": {
  "ap": 0.5174457241857306,
  "roc_auc": 0.9679581434467148,
  "best_f1": 0.6370967741935484,
  "precision_at_100": 0.76,
  "rows": 400000,
  "frauds": 479
 },
 "H2H3_A_S0_raw_cat_native_test100k": {
  "ap": 0.011014768694365318,
  "roc_auc": 0.9090335640202741,
  "best_f1": 0.017543859649122806,
  "precision_at_100": 0.01,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.13980906902008572,
   "ap_std": 0.0057167403062625835
  }
 },
 "H2H3_A_S0_raw_cat_native_val": {
  "ap": 0.005064269340556632,
  "roc_auc": 0.9077626719333673,
  "best_f1": 0.015555555555555557,
  "precision_at_100": 0.0,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_A_S0_raw_xgb_ordinal_test100k": {
  "ap": 0.10814401539631911,
  "roc_auc": 0.9574151174315234,
  "best_f1": 0.26016260162601623,
  "precision_at_100": 0.21,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.5680666454051309,
   "ap_std": 0.02888260426363999
  }
 },
 "H2H3_A_S0_raw_xgb_ordinal_val": {
  "ap": 0.07396881388120294,
  "roc_auc": 0.9521641733723327,
  "best_f1": 0.21772151898734177,
  "precision_at_100": 0.12,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_A_S1_raw_emb_cat_native_test100k": {
  "ap": 0.01096488755738614,
  "roc_auc": 0.9106735257774421,
  "best_f1": 0.04268292682926829,
  "precision_at_100": 0.02,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.19191224908146712,
   "ap_std": 0.010340517844748634
  }
 },
 "H2H3_A_S1_raw_emb_cat_native_val": {
  "ap": 0.00672020757762381,
  "roc_auc": 0.9108439860505907,
  "best_f1": 0.02895927601809955,
  "precision_at_100": 0.01,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_A_S1_raw_emb_xgb_ordinal_test100k": {
  "ap": 0.06984316871623837,
  "roc_auc": 0.9727376357949471,
  "best_f1": 0.19620253164556958,
  "precision_at_100": 0.08,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.5250090547682533,
   "ap_std": 0.02873755523909299
  }
 },
 "H2H3_A_S1_raw_emb_xgb_ordinal_val": {
  "ap": 0.08222346433886228,
  "roc_auc": 0.9769092201949303,
  "best_f1": 0.22833333333333333,
  "precision_at_100": 0.11,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_A_S2_all_cat_native_test100k": {
  "ap": 0.042008343725126365,
  "roc_auc": 0.9224507341079152,
  "best_f1": 0.11078717201166183,
  "precision_at_100": 0.08,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.3972363507377375,
   "ap_std": 0.02266239169706723
  }
 },
 "H2H3_A_S2_all_cat_native_val": {
  "ap": 0.02469901295918239,
  "roc_auc": 0.9296957583227814,
  "best_f1": 0.08070175438596491,
  "precision_at_100": 0.06,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_A_S2_all_xgb_ordinal_test100k": {
  "ap": 0.09394597540573174,
  "roc_auc": 0.9459876758397977,
  "best_f1": 0.19574468085106383,
  "precision_at_100": 0.19,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.5229037303312106,
   "ap_std": 0.02599899453686041
  }
 },
 "H2H3_A_S2_all_xgb_ordinal_val": {
  "ap": 0.084598226464206,
  "roc_auc": 0.9489304122421611,
  "best_f1": 0.1569459172852598,
  "precision_at_100": 0.24,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_D_S0_raw_errors_cat_test100k": {
  "ap": 0.011287908420262852,
  "roc_auc": 0.9076327093487563,
  "best_f1": 0.017543859649122806,
  "precision_at_100": 0.01,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.1436584811464555,
   "ap_std": 0.0063292587810032585
  }
 },
 "H2H3_D_S0_raw_errors_cat_val": {
  "ap": 0.00559982281132356,
  "roc_auc": 0.9087902139498676,
  "best_f1": 0.01839362354383814,
  "precision_at_100": 0.0,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_D_S0_raw_errors_xgb_test100k": {
  "ap": 0.07542195776599113,
  "roc_auc": 0.9585402615214755,
  "best_f1": 0.1596244131455399,
  "precision_at_100": 0.16,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.5237627119210957,
   "ap_std": 0.03291713404381046
  }
 },
 "H2H3_D_S0_raw_errors_xgb_val": {
  "ap": 0.05161050062695581,
  "roc_auc": 0.9581108054625098,
  "best_f1": 0.14132278123233466,
  "precision_at_100": 0.17,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_D_S2_all_errors_cat_test100k": {
  "ap": 0.035547111942925536,
  "roc_auc": 0.9236923032367681,
  "best_f1": 0.11057692307692307,
  "precision_at_100": 0.08,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.38531403739146913,
   "ap_std": 0.020162149425511082
  }
 },
 "H2H3_D_S2_all_errors_cat_val": {
  "ap": 0.0262196307053529,
  "roc_auc": 0.9304594668996954,
  "best_f1": 0.07838983050847458,
  "precision_at_100": 0.06,
  "rows": 500000,
  "frauds": 415
 },
 "H2H3_D_S2_all_errors_xgb_test100k": {
  "ap": 0.039304958973967075,
  "roc_auc": 0.9338820639830896,
  "best_f1": 0.0808080808080808,
  "precision_at_100": 0.06,
  "rows": 100000,
  "frauds": 112,
  "enriched": {
   "prevalence": 0.025,
   "ap_mean": 0.3563624524537072,
   "ap_std": 0.024392002699884983
  }
 },
 "H2H3_D_S2_all_errors_xgb_val": {
  "ap": 0.027679402718941117,
  "roc_auc": 0.9345166415835987,
  "best_f1": 0.08273667462211615,
  "precision_at_100": 0.09,
  "rows": 500000,
  "frauds": 415
 },
 "note": "H1 sample: 2 000 000 rows drawn uniformly
```


## Pretraining runs
```json
{
 "pretrain_causal": {
  "parameters": 6152448,
  "steps": 1200,
  "seconds": 1704.5,
  "final_loss": 0.890300989151001
 },
 "pretrain_coles": {
  "parameters": 6094080,
  "steps": 1200,
  "seconds": 209.3,
  "final_loss": 0.03177965432405472
 },
 "pretrain_gemma_local": {
  "parameters": 6152448,
  "steps": 1200,
  "seconds": 632.2,
  "final_loss": 0.8793105483055115
 },
 "pretrain_gru": {
  "parameters": 6094080,
  "steps": 1200,
  "seconds": 262.0,
  "final_loss": 1.6012614965438843
 },
 "pretrain_gru_s1": {
  "parameters": 6094080,
  "steps": 1200,
  "seconds": 192.3,
  "final_loss": 1.6295281648635864
 },
 "pretrain_lfm_conv": {
  "parameters": 6285056,
  "steps": 1200,
  "seconds": 550.3,
  "final_loss": 0.8758444786071777
 },
 "pretrain_mlm_event": {
  "parameters": 6152448,
  "steps": 1200,
  "seconds": 542.5,
  "final_loss": 1.44046151638031
 },
 "pretrain_mlm_field": {
  "parameters": 6152448,
  "steps": 1200,
  "seconds": 977.1,
  "final_loss": 0.7776517868041992
 },
 "pretrain_pragma_hier": {
  "parameters": 6420992,
  "steps": 1200,
  "seconds": 480.6,
  "final_loss": 1.4677015542984009
 },
 "pretrain_pragma_mask": {
  "parameters": 6156032,
  "steps": 1200,
  "seconds": 525.8,
  "final_loss": 1.2910369634628296
 },
 "pretrain_pragma_time": {
  "parameters": 6223360,
  "steps": 1200,
  "seconds": 614.2,
  "final_loss": 1.0308512449264526
 },
 "pretrain_typed": {
  "parameters": 6156032,
  "steps": 1200,
  "seconds": 475.8,
  "final_loss": 0.8772132396697998
 }
}
```