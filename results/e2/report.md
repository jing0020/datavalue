# E2 results

Warm student on the test set: loss 0.6733, action loss 0.5001, next tool 0.688, next action 0.396 (2 warm evaluation(s); spread 0.0000).

Value = improvement over the warm student (positive = the data helped).

## a_outcome

| arm | draws | windows | loss | action loss | next tool | next action | loss per 100 windows |
|---|---|---|---|---|---|---|---|
| resolved | 3 | 340 | +0.0106 ± 0.0002 | +0.0068 ± 0.0010 | -0.0972 ± 0.0241 | +0.0000 ± 0.0208 | +0.0031 |
| near_miss | 3 | 335 | +0.0117 ± 0.0010 | +0.0078 ± 0.0008 | -0.0625 ± 0.0722 | -0.0069 ± 0.0636 | +0.0035 |
| turn_limit | 3 | 496 | +0.0082 ± 0.0004 | +0.0051 ± 0.0008 | -0.1181 ± 0.0318 | -0.0278 ± 0.0318 | +0.0017 |

Paired differences (first arm minus other), mean and 95% interval over draws:

| contrast | metric | difference | 95% interval | n |
|---|---|---|---|---|
| resolved − near_miss | loss | -0.0011 | [-0.0031, +0.0009] | 3 |
| resolved − near_miss | action_loss | -0.0010 | [-0.0057, +0.0036] | 3 |
| resolved − near_miss | next_tool | -0.0347 | [-0.2736, +0.2042] | 3 |
| resolved − near_miss | next_action | +0.0069 | [-0.1424, +0.1563] | 3 |
| resolved − turn_limit | loss | +0.0024 | [+0.0013, +0.0035] | 3 |
| resolved − turn_limit | action_loss | +0.0018 | [-0.0017, +0.0053] | 3 |
| resolved − turn_limit | next_tool | +0.0208 | [-0.0309, +0.0726] | 3 |
| resolved − turn_limit | next_action | +0.0278 | [-0.1024, +0.1579] | 3 |

## b_rollouts

| arm | draws | windows | loss | action loss | next tool | next action | loss per 100 windows |
|---|---|---|---|---|---|---|---|
| 4x8_tasks | 3 | 268 | +0.0021 ± 0.0015 | +0.0012 ± 0.0016 | -0.0972 ± 0.0434 | -0.0139 ± 0.0524 | +0.0008 |
| 1x32_tasks | 3 | 269 | +0.0085 ± 0.0018 | +0.0052 ± 0.0021 | -0.0694 ± 0.0120 | -0.0208 ± 0.0000 | +0.0031 |

Paired differences (first arm minus other), mean and 95% interval over draws:

| contrast | metric | difference | 95% interval | n |
|---|---|---|---|---|
| 4x8_tasks − 1x32_tasks | loss | -0.0064 | [-0.0086, -0.0042] | 3 |
| 4x8_tasks − 1x32_tasks | action_loss | -0.0040 | [-0.0085, +0.0004] | 3 |
| 4x8_tasks − 1x32_tasks | next_tool | -0.0278 | [-0.1472, +0.0917] | 3 |
| 4x8_tasks − 1x32_tasks | next_action | +0.0069 | [-0.1232, +0.1371] | 3 |

## c_task_mix

| arm | draws | windows | loss | action loss | next tool | next action | loss per 100 windows |
|---|---|---|---|---|---|---|---|
| always_solved | 3 | 288 | +0.0094 ± 0.0002 | +0.0061 ± 0.0006 | -0.0833 ± 0.0551 | -0.0069 ± 0.0318 | +0.0033 |
| mixed_outcome | 3 | 290 | +0.0090 ± 0.0003 | +0.0055 ± 0.0006 | -0.0625 ± 0.0361 | +0.0417 ± 0.0208 | +0.0031 |

Paired differences (first arm minus other), mean and 95% interval over draws:

| contrast | metric | difference | 95% interval | n |
|---|---|---|---|---|
| always_solved − mixed_outcome | loss | +0.0003 | [-0.0008, +0.0015] | 3 |
| always_solved − mixed_outcome | action_loss | +0.0006 | [+0.0005, +0.0006] | 3 |
| always_solved − mixed_outcome | next_tool | -0.0208 | [-0.2463, +0.2046] | 3 |
| always_solved − mixed_outcome | next_action | -0.0486 | [-0.0785, -0.0187] | 3 |

## d_tool_errors

| arm | draws | windows | loss | action loss | next tool | next action | loss per 100 windows |
|---|---|---|---|---|---|---|---|
| low_err | 3 | 284 | +0.0082 ± 0.0013 | +0.0046 ± 0.0007 | -0.0556 ± 0.0318 | -0.0139 ± 0.0241 | +0.0029 |
| high_err | 3 | 286 | +0.0092 ± 0.0015 | +0.0059 ± 0.0011 | -0.1111 ± 0.0241 | -0.0208 ± 0.0551 | +0.0032 |

Paired differences (first arm minus other), mean and 95% interval over draws:

| contrast | metric | difference | 95% interval | n |
|---|---|---|---|---|
| low_err − high_err | loss | -0.0010 | [-0.0040, +0.0020] | 3 |
| low_err − high_err | action_loss | -0.0013 | [-0.0038, +0.0013] | 3 |
| low_err − high_err | next_tool | +0.0556 | [-0.0746, +0.1857] | 3 |
| low_err − high_err | next_action | +0.0069 | [-0.1593, +0.1732] | 3 |

## e_repos

| arm | draws | windows | loss | action loss | next tool | next action | loss per 100 windows |
|---|---|---|---|---|---|---|---|
| 4_repos | 3 | 301 | +0.0087 ± 0.0022 | +0.0052 ± 0.0016 | -0.0833 ± 0.0208 | +0.0347 ± 0.0120 | +0.0029 |
| 32_repos | 3 | 298 | +0.0092 ± 0.0004 | +0.0059 ± 0.0004 | -0.0417 ± 0.0361 | +0.0069 ± 0.0241 | +0.0031 |

Paired differences (first arm minus other), mean and 95% interval over draws:

| contrast | metric | difference | 95% interval | n |
|---|---|---|---|---|
| 4_repos − 32_repos | loss | -0.0004 | [-0.0053, +0.0044] | 3 |
| 4_repos − 32_repos | action_loss | -0.0007 | [-0.0049, +0.0035] | 3 |
| 4_repos − 32_repos | next_tool | -0.0417 | [-0.0934, +0.0101] | 3 |
| 4_repos − 32_repos | next_action | +0.0278 | [-0.0512, +0.1068] | 3 |
