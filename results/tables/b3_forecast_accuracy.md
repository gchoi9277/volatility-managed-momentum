### B3. How well each forecast predicts next month's realized volatility

|                               |   RMSE (vol pts) |   MAE (vol pts) |   Corr with realized |
|:------------------------------|-----------------:|----------------:|---------------------:|
| ('1930-2011', 'Rolling 126d') |            5.58  |           3.53  |                0.682 |
| ('1930-2011', 'EGARCH')       |            4.655 |           2.858 |                0.774 |
| ('2012-2025', 'Rolling 126d') |            6.578 |           4.497 |                0.635 |
| ('2012-2025', 'EGARCH')       |            5.645 |           3.68  |                0.725 |

Realized vol = annualized root mean square of daily momentum returns within the month.
