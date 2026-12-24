# Demo run (rule-based planner, offline)

## Q: What columns are in the data?
- status: `ok`  iterations: 1
- answer: The dataset has 6,000 rows and 14 columns: order_id (text), order_date (date), region (text), store (text), category (text), product (text), channel (text), customer_type (text), units (number), unit_price (number), discount (number), revenue (number), cost (number), profit (number).

## Q: What was total revenue in 2025?
- status: `ok`  iterations: 1
- answer: The total revenue is $807,607.64 (filters: order_date between 2025-01-01 and 2025-12-31), based on 3,117 orders.

## Q: Chart total revenue by region in 2025
- status: `ok`  iterations: 1
- answer: Highest total revenue by region (filters: order_date between 2025-01-01 and 2025-12-31): West with $217,084.82 (26.9% of the total). Next (descending): East $167,832.65; South $152,859.43; North $142,363.75; Central $127,466.99.
- chart: `outputs/charts/total-revenue-by-region-2025.png`

## Q: Show the monthly revenue trend
- status: `ok`  iterations: 1
- answer: Total revenue per period: 24 periods from 2024-01 to 2025-12. Highest was 2025-07 at $99,378.83; lowest was 2024-01 at $39,498.17.
- chart: `outputs/charts/total-revenue-monthly.png`

## Q: Top 5 products by profit
- status: `ok`  iterations: 1
- answer: Highest total profit by product: Trailhead 2P Tent with $94,664.72 (15.7% of the total). Next (descending): Switchback Boots $83,633.88; Nightfall Sleeping Bag $60,726.76; Windbreak Shell Jacket $56,901.29; Ridgeline Daypack $43,031.58. Showing 5 of 18 groups.

## Q: Compare revenue 2024 vs 2025 by category as a chart
- status: `ok`  iterations: 1
- answer: Total revenue by category, 2024 vs 2025: highest change was Hiking (+11.9%, $192,597.73 -> $215,531.08); lowest was Water Sports (-3.6%, $76,424.35 -> $73,680.98).
- chart: `outputs/charts/total-revenue-by-category-2024-vs-2025.png`

## Q: What is the correlation between discount and units?
- status: `ok`  iterations: 1
- answer: The Pearson correlation between discount and units is 0.334 (moderate positive), across 6,000 orders. Correlation does not prove one causes the other.

## Q: Which store had the highest profit in Q3 2025?
- status: `ok`  iterations: 1
- answer: Highest total profit by store (filters: order_date between 2025-07-01 and 2025-09-30): Granite Bay with $14,474.28 (14.1% of the total). Showing 1 of 10 groups.

## Q: Average order value for Online vs In-Store
- status: `ok`  iterations: 1
- answer: Highest average revenue by channel (filters: channel in In-Store, Online): In-Store with $273.46. Next (descending): Online $247.19.
- notes: average order value = mean revenue per order row

## Q: Revenue by regoin
- status: `ok`  iterations: 1
- answer: Highest total revenue by region: West with $421,440.88 (26.7% of the total). Next (descending): East $323,365.63; South $307,317.63; North $266,701.58; Central $257,928.53.
- notes: interpreted 'regoin' as 'region'

## Q: Revenue by flavor
- status: `error`  iterations: 1
- answer: Column 'flavor' does not exist. Available columns: order_id, order_date, region, store, category, product, channel, customer_type, units, unit_price, discount, revenue, cost, profit.

## Q: Delete all rows where region is North
- status: `refused`  iterations: 0
- answer: I am a read-only analyst: I don't modify data, run code, or send data anywhere. Try asking a question about the sales figures instead.

## Q: What's the weather in Lisbon tomorrow?
- status: `refused`  iterations: 0
- answer: I can only answer questions about the loaded sales data (totals, averages, rankings, trends, period comparisons, correlations and charts). That request is outside what I can do.
