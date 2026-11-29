| Scenario | Method | lr | # params | RMSE (m/s) | shallow | deep | shallow high-k | wall (min) |
|---|---|---|---|---|---|---|---|---|
| lens_smooth | initial model | | | 340 | 169 | 135 | 57 | |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 195 | 85 | 182 | 47 | 8.7 |
| marmousi_smooth | initial model | | | 394 | 247 | 516 | 149 | |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 199 | 84 | 279 | 79 | 6.8 |
| overthrust_smooth | initial model | | | 344 | 358 | 320 | 298 | |
| | Hash encoding (ifwi-pub) | 0.3 | 123832 | 199 | 188 | 213 | 174 | 4.1 |
| marmousi_linear | initial model | | | 481 | 339 | 607 | 149 | |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 406 | 148 | 577 | 93 | 7.2 |
| overthrust_linear | initial model | | | 451 | 481 | 405 | 301 | |
| | Hash encoding (ifwi-pub) | 0.3 | 123832 | 261 | 234 | 297 | 203 | 4.1 |
| marmousi_const | initial model | | | 919 | 832 | 1011 | 179 | |
| | Hash encoding (ifwi-pub) | 0.3 | 123832 | 576 | 280 | 794 | 117 | 7.2 |
| overthrust_const | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 211 | 143 | 283 | 127 | 4.1 |
| overthrust_const_fc2 | initial model | | | 1051 | 938 | 1198 | 326 | |
| | Hash encoding (ifwi-pub) | 3 | 123832 | 817 | 690 | 973 | 411 | 4.1 |
| marmousi_const_fc2 | initial model | | | 919 | 832 | 1011 | 179 | |
| | Hash encoding (ifwi-pub) | 1 | 123832 | 725 | 446 | 954 | 180 | 7.3 |
