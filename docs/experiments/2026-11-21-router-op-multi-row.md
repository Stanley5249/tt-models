# Extending the Gemma 4 router to four rows

The batch-1 router could handle up to four rows with a different reduction layout. It replaced `topk_router_gpt` (69 to 72 us per layer) and four reshape and typecast operations.

`7a3ccaf`. `tests/router_check.py --rows 1 2 3 4` against `topk_router_gpt` and an fp32 reference.

Each core writes its B partial rows into rows `slot B + b` of the reducer tile. A binary matrix adds the rows for each token (`J[b, r] = 1` when `r mod B = b mod B`). The reducer RISC picks the top eight experts per row and writes the flat layout the streams expect.

For 3 to 4 rows, we used 8 cores with 11 K tiles each instead of 11 cores with 8 tiles. The partial rows then fit one tile. Using 11 cores and two reducer tiles was no faster.

The router took 37 to 42 us at 1 to 2 rows and 54 to 68 us at 3 to 4 rows. It matched the expert sets from `topk_router_gpt` in 94 to 100% of rows. Where the sets differed, the FP32 reference favored the new router. Maximum weight error against FP32 was 0.0007 for the router and 0.11 for `topk_router_gpt`. Before the compact boundary changes, batch-4 step time fell from 34.8 to 33.8 ms.

We merged the router with the MLP gate|up operation as in batch 1.
