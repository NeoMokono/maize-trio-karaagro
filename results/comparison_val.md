# Run comparison (val)

## AP50 per class (%)

| Run | Egg | Larva | Frass | Damage | Healthy | Streak | mAP50 (macro) | mAP50-95 | FAW mean AP50 | Rare mean AP50 | Egg R@P0.5 | Egg AP50 95% CI | Larva R@P0.5 | Larva AP50 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R00-base | 19.9 | 85.8 | 21.8 | 31.7 | 77.5 | 79.7 | 52.7 | 27.6 | 39.8 | 52.9 | 11.9 | 13.1 to 28.6 | 88.3 | 81.0 to 89.9 |
| R01-mixup | 18.8 | 89.1 | 22.0 | 31.0 | 78.1 | 78.8 | 53.0 | 27.7 | 40.2 | 54.0 | 7.0 | 12.7 to 27.1 | 91.8 | 84.4 to 92.8 |
| R02-rfs | 11.4 | 86.7 | 20.4 | 29.3 | 76.7 | 78.7 | 50.5 | 26.2 | 36.9 | 49.1 | 0.7 | 6.8 to 18.5 | 92.2 | 81.8 to 91.6 |
| R03-clspw | 16.0 | 87.7 | 21.7 | 31.6 | 76.5 | 78.5 | 52.0 | 27.3 | 39.2 | 51.8 | 0.7 | 10.7 to 24.0 | 91.3 | 82.7 to 91.7 |
| R04-frassdown | 11.6 | 85.6 | 11.1 | 23.5 | 77.4 | 78.0 | 47.9 | 25.7 | 32.9 | 48.6 | 5.6 | 6.8 to 18.0 | 89.2 | 80.8 to 90.1 |

## Recall per class (%)

R = recall at the confidence that maximises mean F1 (Ultralytics). R@P0.5 = highest recall with precision at least 0.5.

| Run | egg R | egg R@P0.5 | larva R | larva R@P0.5 | frass R | frass R@P0.5 | damage R | damage R@P0.5 | healthy R | healthy R@P0.5 | streak R | streak R@P0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R00-base | 19.1 | 11.9 | 85.7 | 88.3 | 21.9 | 13.6 | 31.4 | 28.7 | 80.8 | 86.5 | 77.1 | 83.8 |
| R01-mixup | 21.0 | 7.0 | 87.9 | 91.8 | 21.0 | 13.7 | 30.0 | 27.2 | 80.3 | 86.4 | 76.5 | 82.1 |
| R02-rfs | 20.3 | 0.7 | 86.1 | 92.2 | 20.9 | 13.3 | 29.4 | 27.2 | 78.3 | 85.9 | 74.3 | 82.8 |
| R03-clspw | 23.0 | 0.7 | 86.1 | 91.3 | 20.2 | 13.5 | 29.8 | 28.3 | 79.3 | 85.5 | 76.0 | 82.6 |
| R04-frassdown | 31.5 | 5.6 | 85.7 | 89.2 | 6.1 | 6.4 | 21.5 | 17.8 | 76.6 | 86.1 | 73.3 | 82.2 |

## Success rule vs R00-base

Egg AP50 at least +10 points, and none of damage, healthy, streak down by more than 2 points.

| Run | Egg change | Larva change | Worst change among damage, healthy, streak | Meets the rule? |
|---|---|---|---|---|
| R01-mixup | -1.1 | +3.4 | -0.9 (streak) | no |
| R02-rfs | -8.6 | +0.9 | -2.4 (damage) | no |
| R03-clspw | -4.0 | +1.9 | -1.3 (streak) | no |
| R04-frassdown | -8.4 | -0.2 | -8.2 (damage) | no |

## Best run on val

R00-base: highest egg AP50 (19.9); macro AP50 52.7. (Rule: highest egg AP50, tie-break macro AP50.)
