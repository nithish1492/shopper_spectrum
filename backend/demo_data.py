"""Small reproducible demo dataset so the app runs before a real CSV is supplied."""
import numpy as np
import pandas as pd

def make_demo_data(n_customers=260, seed=19):
    rng = np.random.default_rng(seed)
    products = ["CERAMIC MUG", "VINTAGE SPOT BEAKER", "WOODEN FRAME", "JUMBO BAG RED RETROSPOT", "REGENCY CAKESTAND 3 TIER", "HEART OF WICKER SMALL", "POTTING SHED CANDLE", "PANTRY CHOPPING BOARD", "BLUE VINTAGE SPOT BEAKER", "PINK VINTAGE SPOT BEAKER", "ALARM CLOCK BAKELIKE", "SET OF 3 CAKE TINS"]
    countries = ["United Kingdom", "Germany", "France", "Spain", "Netherlands", "EIRE"]
    rows=[]; base=pd.Timestamp("2023-12-01")
    for c in range(n_customers):
        segment=c%4
        count=[rng.integers(12,30),rng.integers(5,13),rng.integers(1,5),rng.integers(1,4)][segment]
        age=[rng.integers(0,18),rng.integers(5,75),rng.integers(80,260),rng.integers(150,360)][segment]
        for j in range(count):
            inv=f"{c:04d}{j:03d}"
            date=base-pd.Timedelta(days=int(age+rng.integers(0,35)))
            basket=rng.choice(products,size=int(rng.integers(1,4)),replace=False)
            for p in basket:
                qty=int(rng.integers(1,7)); price=float(rng.choice([2.5,4.95,7.5,12.99,18.0,24.5]))
                rows.append((inv, f"P{products.index(p):03d}", p, qty, date, price, str(10000+c), rng.choice(countries)))
    return pd.DataFrame(rows,columns=["InvoiceNo","StockCode","Description","Quantity","InvoiceDate","UnitPrice","CustomerID","Country"])
