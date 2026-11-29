| Scenario | Method | lr | # params | RMSE (m/s) | shallow | deep | shallow high-k | wall (min) |
|---|---|---|---|---|---|---|---|---|
| lens_smooth | initial model | | | 340 | 169 | 135 | 57 | |
| | SIREN 3x128 | 3 | 33537 | 278 | 91 | 166 | 50 | 5.7 |
| marmousi_smooth | initial model | | | 394 | 247 | 516 | 149 | |
| | SIREN 3x128 | 3 | 33537 | 273 | 135 | 375 | 104 | 6.8 |
| overthrust_smooth | initial model | | | 344 | 358 | 320 | 298 | |
| | SIREN 3x128 | 10 | 33537 | 190 | 184 | 199 | 169 | 1.9 |
| marmousi_linear | initial model | | | 481 | 339 | 607 | 149 | |
| | SIREN 3x128 | 10 | 33537 | 374 | 155 | 526 | 109 | 7.3 |
| overthrust_linear | initial model | | | 451 | 481 | 405 | 301 | |
| | SIREN 3x128 | 3 | 33537 | 332 | 329 | 335 | 245 | 4.1 |
| marmousi_const | initial model | | | 919 | 832 | 1011 | 179 | |
| | SIREN 3x128 | 1 | 33537 | 665 | 205 | 955 | 142 | 7.3 |
| overthrust_const | initial model | | | 1051 | 938 | 1198 | 326 | |
| | SIREN 3x128 | 3 | 33537 | 492 | 390 | 611 | 288 | 2.9 |
| overthrust_const_fc2 | initial model | | | 1051 | 938 | 1198 | 326 | |
| | SIREN 6x128 (ifwi-pub) | 1 | 98688 | 932 | 450 | 1356 | 345 | 4.1 |
| marmousi_const_fc2 | initial model | | | 919 | 832 | 1011 | 179 | |
| | SIREN 6x128 (ifwi-pub) | 1 | 98688 | 1013 | 395 | 1433 | 139 | 7.3 |
