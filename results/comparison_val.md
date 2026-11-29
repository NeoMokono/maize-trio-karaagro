# Run comparison (val)

## AP50 per class (%)

| Run | Egg | Larva | Frass | Damage | Healthy | Streak | mAP50 (macro) | mAP50-95 | FAW mean AP50 | Rare mean AP50 | Egg R@P0.5 | Egg AP50 95% CI | Larva R@P0.5 | Larva AP50 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R00-base | 19.9 | 85.8 | 21.8 | 31.7 | 77.5 | 79.7 | 52.7 | 27.6 | 39.8 | 52.9 | 11.9 | 13.1 to 28.6 | 88.3 | 81.0 to 89.9 |

## Recall per class (%)

R = recall at the confidence that maximises mean F1 (Ultralytics). R@P0.5 = highest recall with precision at least 0.5.

| Run | egg R | egg R@P0.5 | larva R | larva R@P0.5 | frass R | frass R@P0.5 | damage R | damage R@P0.5 | healthy R | healthy R@P0.5 | streak R | streak R@P0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R00-base | 19.1 | 11.9 | 85.7 | 88.3 | 21.9 | 13.6 | 31.4 | 28.7 | 80.8 | 86.5 | 77.1 | 83.8 |

## Success rule vs R00-base

Egg AP50 at least +10 points, and none of damage, healthy, streak down by more than 2 points.

_(nothing to show)_

## Best run on val

R00-base: highest egg AP50 (19.9); macro AP50 52.7. (Rule: highest egg AP50, tie-break macro AP50.)
