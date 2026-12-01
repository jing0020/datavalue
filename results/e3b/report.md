# E3b: selection test with matched free signals

Warm student: loss 0.6733, action loss 0.5001, next tool 0.667, next action 0.375 (greedy, no repetition penalty; 2 evaluations). 33 runs.

Value = improvement over the warm student (positive = helped).

## Values by arm (mean ± sd over draws)

| estimator | arm | draws | windows | loss | action loss | next tool | next action |
|---|---|---|---|---|---|---|---|
| coherence | coherent | 3 | 305 | +0.0101 ± 0.0011 | +0.0067 ± 0.0002 | -0.0556 ± 0.0318 | +0.0208 ± 0.0208 |
| coherence | diverse | 3 | 302 | +0.0096 ± 0.0007 | +0.0058 ± 0.0005 | -0.0486 ± 0.0120 | +0.0139 ± 0.0481 |
| less_probe | bottom | 3 | 306 | +0.0092 ± 0.0007 | +0.0054 ± 0.0012 | -0.0139 ± 0.0481 | +0.0278 ± 0.0434 |
| less_probe | top | 3 | 302 | +0.0104 ± 0.0006 | +0.0070 ± 0.0006 | -0.0278 ± 0.0434 | +0.0694 ± 0.0601 |
| less_test | bottom | 3 | 301 | +0.0062 ± 0.0020 | +0.0033 ± 0.0023 | -0.0833 ± 0.0551 | -0.0069 ± 0.0120 |
| less_test | top | 3 | 301 | +0.0115 ± 0.0010 | +0.0081 ± 0.0005 | -0.0833 ± 0.0361 | +0.0069 ± 0.0318 |
| random | matched | 3 | 301 | +0.0089 ± 0.0016 | +0.0058 ± 0.0012 | -0.0417 ± 0.0722 | +0.0139 ± 0.0524 |
| tracin_probe | bottom | 3 | 307 | +0.0086 ± 0.0013 | +0.0049 ± 0.0019 | -0.0833 ± 0.0551 | -0.0208 ± 0.0417 |
| tracin_probe | top | 3 | 301 | +0.0095 ± 0.0003 | +0.0059 ± 0.0007 | -0.0833 ± 0.0361 | +0.0417 ± 0.0551 |
| warm_loss | bottom | 3 | 308 | +0.0090 ± 0.0010 | +0.0056 ± 0.0011 | -0.0486 ± 0.0120 | +0.0486 ± 0.0318 |
| warm_loss | top | 3 | 301 | +0.0108 ± 0.0011 | +0.0074 ± 0.0010 | -0.0208 ± 0.0000 | +0.0347 ± 0.0524 |

## Paired contrasts (mean and 95% interval over draws)

| estimator | contrast | metric | difference | 95% interval | n |
|---|---|---|---|---|---|
| coherence | diverse − coherent | loss | -0.0005 | [-0.0039, +0.0029] | 3 |
| coherence | diverse − coherent | action_loss | -0.0009 | [-0.0020, +0.0002] | 3 |
| coherence | diverse − coherent | next_action | -0.0069 | [-0.1732, +0.1593] | 3 |
| coherence | diverse − random | loss | +0.0007 | [-0.0026, +0.0040] | 3 |
| coherence | diverse − random | action_loss | -0.0000 | [-0.0019, +0.0018] | 3 |
| coherence | diverse − random | next_action | +0.0000 | [-0.2370, +0.2370] | 3 |
| coherence | coherent − random | loss | +0.0012 | [-0.0053, +0.0077] | 3 |
| coherence | coherent − random | action_loss | +0.0009 | [-0.0018, +0.0036] | 3 |
| coherence | coherent − random | next_action | +0.0069 | [-0.1125, +0.1264] | 3 |
| less_probe | top − bottom | loss | +0.0012 | [+0.0009, +0.0015] | 3 |
| less_probe | top − bottom | action_loss | +0.0016 | [-0.0006, +0.0038] | 3 |
| less_probe | top − bottom | next_action | +0.0417 | [-0.1953, +0.2787] | 3 |
| less_probe | top − random | loss | +0.0015 | [-0.0008, +0.0038] | 3 |
| less_probe | top − random | action_loss | +0.0012 | [-0.0005, +0.0028] | 3 |
| less_probe | top − random | next_action | +0.0556 | [-0.2099, +0.3210] | 3 |
| less_probe | bottom − random | loss | +0.0003 | [-0.0018, +0.0024] | 3 |
| less_probe | bottom − random | action_loss | -0.0004 | [-0.0019, +0.0010] | 3 |
| less_probe | bottom − random | next_action | +0.0139 | [-0.1441, +0.1719] | 3 |
| less_test | top − bottom | loss | +0.0053 | [+0.0012, +0.0093] | 3 |
| less_test | top − bottom | action_loss | +0.0048 | [-0.0019, +0.0114] | 3 |
| less_test | top − bottom | next_action | +0.0139 | [-0.0651, +0.0929] | 3 |
| less_test | top − random | loss | +0.0026 | [-0.0018, +0.0069] | 3 |
| less_test | top − random | action_loss | +0.0022 | [-0.0018, +0.0063] | 3 |
| less_test | top − random | next_action | -0.0069 | [-0.1264, +0.1125] | 3 |
| less_test | bottom − random | loss | -0.0027 | [-0.0053, -0.0002] | 3 |
| less_test | bottom − random | action_loss | -0.0025 | [-0.0068, +0.0017] | 3 |
| less_test | bottom − random | next_action | -0.0208 | [-0.1760, +0.1343] | 3 |
| tracin_probe | top − bottom | loss | +0.0009 | [-0.0017, +0.0034] | 3 |
| tracin_probe | top − bottom | action_loss | +0.0010 | [-0.0030, +0.0049] | 3 |
| tracin_probe | top − bottom | next_action | +0.0625 | [-0.1629, +0.2879] | 3 |
| tracin_probe | top − random | loss | +0.0006 | [-0.0028, +0.0039] | 3 |
| tracin_probe | top − random | action_loss | +0.0001 | [-0.0020, +0.0021] | 3 |
| tracin_probe | top − random | next_action | +0.0278 | [-0.1302, +0.1858] | 3 |
| tracin_probe | bottom − random | loss | -0.0003 | [-0.0015, +0.0009] | 3 |
| tracin_probe | bottom − random | action_loss | -0.0009 | [-0.0029, +0.0010] | 3 |
| tracin_probe | bottom − random | next_action | -0.0347 | [-0.1649, +0.0954] | 3 |
| warm_loss | top − bottom | loss | +0.0018 | [-0.0018, +0.0054] | 3 |
| warm_loss | top − bottom | action_loss | +0.0018 | [-0.0023, +0.0058] | 3 |
| warm_loss | top − bottom | next_action | -0.0139 | [-0.1801, +0.1524] | 3 |
| warm_loss | top − random | loss | +0.0019 | [-0.0045, +0.0083] | 3 |
| warm_loss | top − random | action_loss | +0.0016 | [-0.0038, +0.0070] | 3 |
| warm_loss | top − random | next_action | +0.0208 | [-0.0826, +0.1243] | 3 |
| warm_loss | bottom − random | loss | +0.0001 | [-0.0036, +0.0039] | 3 |
| warm_loss | bottom − random | action_loss | -0.0002 | [-0.0035, +0.0032] | 3 |
| warm_loss | bottom − random | next_action | +0.0347 | [-0.0729, +0.1424] | 3 |

## Predicted tool at the decision points

| tool | reference | warm (per evaluation) | after training (mean per run) |
|---|---|---|---|
| execute_bash | 27 | 25.0 | 29.3 |
| none | 0 | 2.0 | 3.8 |
| str_replace_editor | 21 | 21.0 | 14.8 |