# Where I used AI, and what I fixed

1. AI helped draft the script structure (load, fetch, merge, test). I reviewed the functions, executed the code, and fixed issues during testing.

2. Footnote 7: The default `read_csv` behaviour can convert the valid loyalty tier `'None'` into NaN. Fixed using `keep_default_na=False, na_values=[""]`.

3. Fetch design: The initial approach considered making API calls per booking row. I changed this to one request per city for the required date range, with retry handling, timeout, schema validation, and disk caching.

4. Timezone handling: Added `timezone=Asia/Kolkata` so daily weather records align with local check-in dates instead of potentially misaligning due to UTC-based dates.

5. Data cleaning: Removed invalid stays, bookings made before customer signup, and zero-room bookings (footnotes 1–3) before analysis. Audit counts are printed to track excluded records.

6. Testing flaw: The first test showed a +7.9 percentage-point rain gap even with random synthetic weather because monsoon months have their own cancellation patterns. I added a same-month comparison, which showed a -0.5 percentage-point difference on the same synthetic data.

7. Financial analysis: Added booked-value comparisons across weather conditions. Only `Completed` bookings count as realized revenue. The `total_amount` of cancelled and no-show bookings is treated as hypothetical booking value, not actual revenue loss (footnote 8).

8. Extreme temperature: Initially, extreme temperature included only the hottest days. I changed it to include both the hottest and coldest 10% of days per city, since Manali can experience extreme cold. I also simplified the dashboard to focus on the assessment questions.