| Scenario | Method | lr | # params | RMSE (m/s) | shallow | deep | shallow high-k | wall (min) |
|---|---|---|---|---|---|---|---|---|
| lens_smooth | initial model | | | 340 | 169 | 135 | 57 | |
| | Conventional FWI | 16 | 28800 | 163 | 100 | 103 | 80 | 2.6 |
| | Gaussian (fixed N), N = 1596 | 2 | 9576 | 167 | 56 | 135 | 43 | 3.0 |
| | Gaussian (adaptive), N 200 -> 1200 | 2 | 7200 | 204 | 89 | 204 | 46 | 4.0 |
| | Gaussian (Gauss-FWI refinement), N 706 -> 3942 | 1 | 23652 | 159 | 57 | 134 | 41 | 4.9 |
| | SIREN 3x128 | 3 | 33537 | 278 | 91 | 166 | 50 | 5.7 |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 195 | 85 | 182 | 47 | 8.7 |
| marmousi_smooth | initial model | | | 394 | 247 | 516 | 149 | |
| | Conventional FWI | 8 | 95200 | 196 | 85 | 274 | 78 | 6.8 |
| | Gaussian (fixed N), N = 2394 | 0.5 | 14364 | 214 | 98 | 298 | 88 | 7.2 |
| | Gaussian (adaptive), N 600 -> 3600 | 2 | 21600 | 258 | 114 | 360 | 97 | 6.8 |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.25 | 24576 | 240 | 112 | 332 | 95 | 7.3 |
| | SIREN 3x128 | 3 | 33537 | 273 | 135 | 375 | 104 | 6.8 |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 199 | 84 | 279 | 79 | 6.8 |
| overthrust_smooth | initial model | | | 344 | 358 | 320 | 298 | |
| | Conventional FWI | 1 | 37200 | 174 | 178 | 167 | 167 | 3.0 |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 232 | 211 | 260 | 193 | 4.1 |
| | Gaussian (adaptive), N 248 -> 1500 | 1 | 9000 | 289 | 261 | 326 | 210 | 1.9 |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.125 | 24564 | 221 | 216 | 228 | 196 | 5.2 |
| | SIREN 3x128 | 10 | 33537 | 190 | 184 | 199 | 169 | 1.9 |
| | Hash encoding (ifwi-pub) | 0.3 | 123832 | 199 | 188 | 213 | 174 | 4.1 |
| marmousi_linear | initial model | | | 481 | 339 | 607 | 149 | |
| | Conventional FWI | 8 | 95200 | 441 | 199 | 615 | 125 | 7.2 |
| | Gaussian (fixed N), N = 2394 | 2 | 14364 | 310 | 101 | 444 | 92 | 7.2 |
| | Gaussian (adaptive), N 600 -> 3600 | 4 | 21600 | 328 | 111 | 468 | 102 | 7.2 |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.5 | 24576 | 371 | 123 | 531 | 97 | 7.3 |
| | SIREN 3x128 | 10 | 33537 | 374 | 155 | 526 | 109 | 7.3 |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 406 | 148 | 577 | 93 | 7.2 |
| overthrust_linear | initial model | | | 451 | 481 | 405 | 301 | |
| | Conventional FWI | 2 | 37200 | 262 | 262 | 262 | 233 | 4.1 |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 244 | 221 | 275 | 200 | 4.2 |
| | Gaussian (adaptive), N 248 -> 1500 | 0.5 | 9000 | 306 | 282 | 338 | 228 | 4.1 |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.25 | 24564 | 260 | 253 | 268 | 217 | 3.4 |
| | SIREN 3x128 | 3 | 33537 | 332 | 329 | 335 | 245 | 4.1 |
| | Hash encoding (ifwi-pub) | 0.3 | 123832 | 261 | 234 | 297 | 203 | 4.1 |
| marmousi_const | initial model | | | 919 | 832 | 1011 | 179 | |
| | Conventional FWI | 8 | 95200 | 610 | 214 | 870 | 106 | 6.9 |
| | Gaussian (fixed N), N = 2394 | 1 | 14364 | 414 | 142 | 592 | 107 | 6.8 |
| | Gaussian (adaptive), N 600 -> 3600 | 2 | 21600 | 415 | 155 | 589 | 107 | 6.8 |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.25 | 24576 | 388 | 143 | 551 | 112 | 7.3 |
| | SIREN 3x128 | 1 | 33537 | 665 | 205 | 955 | 142 | 7.3 |
| | Hash encoding (ifwi-pub) | 0.3 | 123832 | 576 | 280 | 794 | 117 | 7.2 |
| overthrust_const | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Conventional FWI | 0.5 | 37200 | 1054 | 911 | 1234 | 367 | 4.1 |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 290 | 208 | 380 | 188 | 4.1 |
| | Gaussian (adaptive), N 248 -> 1500 | 1 | 9000 | 306 | 247 | 376 | 209 | 5.5 |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.5 | 24564 | 280 | 220 | 350 | 200 | 3.4 |
| | SIREN 3x128 | 3 | 33537 | 492 | 390 | 611 | 288 | 2.9 |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 211 | 143 | 283 | 127 | 4.1 |
| overthrust_const_fc2 | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Conventional FWI | 1 | 37200 | 1015 | 901 | 1161 | 400 | 4.1 |
| | Gaussian (fixed N), N = 1995 | 1 | 11970 | 570 | 290 | 823 | 166 | 4.1 |
| | Gaussian (adaptive), N 248 -> 1500 | 1 | 9000 | 547 | 314 | 769 | 202 | 5.6 |
| | Gaussian (Gauss-FWI refinement), N 1494 -> 4094 | 0.5 | 24564 | 494 | 364 | 638 | 200 | 3.5 |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 817 | 690 | 973 | 411 | 4.1 |
| | SIREN 6x128 (ifwi-pub) | 1 | 98688 | 932 | 450 | 1356 | 345 | 4.1 |
| marmousi_const_fc2 | initial model | | | 919 | 832 | 1011 | 179 | |
| | Conventional FWI | 4 | 95200 | 776 | 531 | 990 | 299 | 7.2 |
| | Gaussian (fixed N), N = 2394 | 1 | 14364 | 852 | 346 | 1201 | 151 | 7.3 |
| | Gaussian (adaptive), N 600 -> 3600 | 2 | 21600 | 875 | 536 | 1153 | 190 | 7.3 |
| | Gaussian (Gauss-FWI refinement), N 1900 -> 4096 | 0.125 | 24576 | 691 | 333 | 954 | 151 | 7.3 |
| | Hash encoding (ifwi-pub) | 1 | 123832 | 725 | 446 | 954 | 180 | 7.3 |
| | SIREN 6x128 (ifwi-pub) | 1 | 98688 | 1013 | 395 | 1433 | 139 | 7.3 |
