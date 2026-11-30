# Run comparison (test)

## AP50 per class (%)

| Run | Egg | Larva | Frass | Damage | Healthy | Streak | mAP50 (macro) | mAP50-95 | FAW mean AP50 | Rare mean AP50 | Egg R@P0.5 | Egg AP50 95% CI | Larva R@P0.5 | Larva AP50 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R00-base | 9.9 | 85.4 | 23.2 | 27.8 | 76.4 | 78.1 | 50.1 | 25.9 | 36.6 | 47.6 | 0.0 | 5.6 to 16.0 | 90.1 | 80.2 to 90.4 |
| R01-mixup | 8.8 | 85.3 | 23.2 | 27.8 | 76.6 | 79.1 | 50.1 | 26.5 | 36.3 | 47.1 | 0.0 | 5.2 to 14.6 | 90.1 | 80.0 to 90.4 |
| R02-rfs | 8.7 | 86.7 | 20.6 | 25.2 | 76.1 | 77.7 | 49.2 | 25.7 | 35.3 | 47.7 | 1.8 | 4.9 to 14.7 | 91.5 | 82.0 to 91.4 |
| R03-clspw | 10.7 | 84.5 | 21.5 | 27.4 | 75.0 | 77.6 | 49.5 | 25.9 | 36.0 | 47.6 | 0.0 | 5.5 to 18.4 | 87.9 | 79.3 to 89.6 |
| R04-frassdown | 4.7 | 86.0 | 10.0 | 19.3 | 75.6 | 77.8 | 45.6 | 24.3 | 30.0 | 45.4 | 0.0 | 2.7 to 8.5 | 89.2 | 81.1 to 91.0 |

## Recall per class (%)

R = recall at the confidence that maximises mean F1 (Ultralytics). R@P0.5 = highest recall with precision at least 0.5.

| Run | egg R | egg R@P0.5 | larva R | larva R@P0.5 | frass R | frass R@P0.5 | damage R | damage R@P0.5 | healthy R | healthy R@P0.5 | streak R | streak R@P0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R00-base | 11.3 | 0.0 | 83.4 | 90.1 | 22.1 | 17.4 | 26.3 | 24.4 | 78.6 | 85.7 | 76.3 | 82.9 |
| R01-mixup | 13.1 | 0.0 | 86.1 | 90.1 | 21.8 | 17.0 | 26.9 | 24.3 | 78.7 | 86.0 | 78.3 | 83.4 |
| R02-rfs | 14.9 | 1.8 | 86.1 | 91.5 | 23.2 | 13.9 | 26.0 | 21.4 | 77.4 | 85.9 | 75.5 | 81.7 |
| R03-clspw | 17.3 | 0.0 | 85.7 | 87.9 | 19.8 | 16.1 | 25.2 | 22.7 | 77.1 | 85.0 | 76.0 | 82.3 |
| R04-frassdown | 19.6 | 0.0 | 85.2 | 89.2 | 7.0 | 4.2 | 18.2 | 13.4 | 76.4 | 85.0 | 75.4 | 81.9 |

## Success rule vs R00-base

Egg AP50 at least +10 points, and none of damage, healthy, streak down by more than 2 points.

| Run | Egg change | Larva change | Worst change among damage, healthy, streak | Meets the rule? |
|---|---|---|---|---|
| R01-mixup | -1.0 | -0.1 | +0.0 (damage) | no |
| R02-rfs | -1.2 | +1.3 | -2.6 (damage) | no |
| R03-clspw | +0.9 | -0.9 | -1.3 (healthy) | no |
| R04-frassdown | -5.1 | +0.6 | -8.5 (damage) | no |
