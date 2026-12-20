## Scores (3 staged clips)

| rule                          |   ('SAM ViT-B', 'caught') |   ('SAM ViT-B', 'missed') |   ('SAM ViT-B', 'false alerts') |   ('MobileSAM', 'caught') |   ('MobileSAM', 'missed') |   ('MobileSAM', 'false alerts') |
|:------------------------------|--------------------------:|--------------------------:|--------------------------------:|--------------------------:|--------------------------:|--------------------------------:|
| distance                      |                         3 |                         0 |                               8 |                         3 |                         0 |                               8 |
| learned                       |                         1 |                         2 |                               0 |                         0 |                         3 |                               1 |
| learned + drink changed       |                         1 |                         2 |                               0 |                         0 |                         3 |                               0 |
| no-hand motion (experimental) |                         0 |                         3 |                               1 |                         0 |                         3 |                               1 |
| rules                         |                         3 |                         0 |                               7 |                         3 |                         0 |                               6 |
| rules + drink changed         |                         2 |                         1 |                               0 |                         2 |                         1 |                               0 |
| v2                            |                         3 |                         0 |                               6 |                         3 |                         0 |                               5 |
| v2 + drink changed            |                         2 |                         1 |                               0 |                         2 |                         1 |                               0 |
| v2 level: possible spiking    |                         3 |                         0 |                               0 |                         3 |                         0 |                               0 |
| v2 level: watch or higher     |                         3 |                         0 |                               1 |                         3 |                         0 |                               1 |

## Runtime per clip (Colab T4, processing loop only)

| sam       | clip         |   frames |   loop_s |   fps |   sam_relations_s |   cup_s |   pose_s |   draw_write_s |   after_loop_s |   relation_runs | weights       |
|:----------|:-------------|---------:|---------:|------:|------------------:|--------:|---------:|---------------:|---------------:|----------------:|:--------------|
| SAM ViT-B | staged_A_66s |     1998 |   350.02 |  5.71 |            219.48 |   44.03 |    42.81 |          32.97 |         208.02 |             332 | sam_b.pt      |
| SAM ViT-B | staged_B_13s |      394 |    57.65 |  6.83 |             33.02 |    8.12 |     7.69 |           6.89 |          46.99 |              57 | sam_b.pt      |
| SAM ViT-B | staged_C_48s |     1435 |   233.59 |  6.14 |            150.25 |   28.99 |    27.77 |          19.44 |         125.05 |             237 | sam_b.pt      |
| MobileSAM | staged_A_66s |     1998 |   216.86 |  9.21 |             88.21 |   43.99 |    42.32 |          31.88 |         208.94 |             332 | mobile_sam.pt |
| MobileSAM | staged_B_13s |      394 |    38.67 | 10.19 |             12.67 |    8.74 |     8.05 |           7.16 |          48.65 |              57 | mobile_sam.pt |
| MobileSAM | staged_C_48s |     1435 |   141.86 | 10.12 |             56.64 |   29.54 |    28.51 |          19.91 |         131.61 |             237 | mobile_sam.pt |

## Total

| sam       |   frames |   loop_s |   sam_relations_s |   relation_runs |   fps |   sam_ms_per_run |   sam_share_% |
|:----------|---------:|---------:|------------------:|----------------:|------:|-----------------:|--------------:|
| MobileSAM |     3827 |   397.39 |            157.52 |             626 |  9.63 |            251.6 |          39.6 |
| SAM ViT-B |     3827 |   641.26 |            402.75 |             626 |  5.97 |            643.4 |          62.8 |
