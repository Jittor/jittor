# Find nearest vectors by cosine similarity and check a blockwise search

After a model encodes images or text as vectors, how can each query find its two closest matches? Start with five two-dimensional directions whose scores you can check by hand. Then search blocks of the database and keep the original item IDs. This lesson uses a CPU and locally generated data.

## Represent one item per row

The database holds five items and there are three queries. Each row gives eastward and northward components. The row number is the database ID and `names` maps IDs to directions. Vectors have different lengths, but only direction should matter here.

<!-- cell:1 -->

A zero vector has no direction. Here the input checks reject zero vectors. A real system can filter invalid items during indexing or return no match for a query without usable features. Keep original IDs separately if filtering changes row numbers.

## Turn cosine similarity into matrix multiplication

Divide each row by its Euclidean length. The dot product of two unit vectors equals their cosine similarity. Multiply the `(3, 2)` query matrix by the transposed `(2, 5)` database to obtain `(3, 5)` scores. Entry i, j compares query i with item j.

<!-- cell:2 -->

The first query is `[4, 1]`. Its similarity to east is `4 / √17 ≈ 0.970` and to northeast is `5 / √34 ≈ 0.857`. These should be the top two scores in that row.

## Select the top k along the database axis

`dim=1` ranks each row independently. `topk` returns values and indices in that order, both shaped `(3, 2)`. Check them against a full NumPy sort, including the correspondence between scores and indices.

<!-- cell:3 -->

Expect east and northeast, north and northeast, then south and east. The selected scores have no ties in this example. Different algorithms may return different tied items. Define a secondary sort key if the application requires deterministic tie breaking.

## Gather scores by row and fetch full item vectors by ID

Use the same index matrix for two different lookups. Every query needs its own column IDs in the score matrix, so use `gather`. In the database each ID selects a whole row. Flatten the IDs for `index_select`, then restore the query and candidate axes.

<!-- cell:4 -->

The axes of `selected_items` represent queries, candidates and features. `queries.unsqueeze(1)` inserts a singleton candidate axis so each query multiplies its two matching candidates. Summing along the feature axis should recover the original scores.

## Preserve global item IDs in a blockwise search

With B queries and N items the full matrix has B × N elements. Split the database into blocks of at most W rows. Compute at most B × W scores at a time, then merge the block’s top k with the previous candidates. An item outside a block’s top k already has at least k alternatives that score as well, so it can be discarded.

There are two index spaces. Add `offset` to local indices to recover database IDs. The second `topk` returns positions in the merged candidate table, so gather the actual IDs from `candidate_ids`. Use `min` when a block or the current candidate set contains fewer than k items.

<!-- cell:5 -->

Synchronize the retained scores and IDs after each merge so earlier blocks are evaluated before the loop ends. This makes the computation boundaries explicit. Throughput depends on the block width, synchronization frequency and device. The lesson keeps a full matrix for comparison. A blockwise search on its own does not need to construct it.

## Measure how often the desired item is returned

Suppose each query has one labeled target ID. Reshape the labels to `(3, 1)`, compare them to the `(3, 2)` retrieved IDs and check whether at least one candidate matches per query.

<!-- cell:6 -->

The first two queries hit. Target ID two is absent from the third pair, giving a hit rate of `2/3`. This metric gives the same credit for first and second place. Also inspect top-one accuracy if the first result matters most.
