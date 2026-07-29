# Data sources and licensing

## Banco Central do Brasil

The `fetch-bcb` command uses the official SGS JSON service in bounded date
chunks:

- series 12: daily CDI percentage;
- series 433: monthly IPCA percentage.

The adapter records the series code in column names and does not replace missing
values.

## B3

Ibovespa is documented by B3 as a total-return BRL index. Obtain historical data
from an official B3 download or another source whose redistribution terms you
have reviewed, then pass the file to `analyze-csv`.

## ANBIMA

The IMA family measures theoretical portfolios of Brazilian federal government
bonds. IMA-B 5 is the intended first fixed-income case. ANBIMA data products can
have access or licensing conditions, so this repository provides a validated
CSV adapter rather than redistributing a historical file.

## Repository policy

Raw and processed market data directories are ignored by Git. The repository
stores acquisition code, source metadata and synthetic test fixtures—not
third-party datasets.
