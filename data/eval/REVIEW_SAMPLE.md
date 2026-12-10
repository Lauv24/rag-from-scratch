# Question set: review sample

15 of the 101 questions, picked at random (plus 2 multi-evidence and 2 unanswerable).
Each gold quote was checked automatically to exist in the parsed docs. Please check: is the question natural, is the answer right, does the quote really support it?

### q080 (factual, test)
**Q:** Is UPDATE ... FROM standard SQL?

**Reference answer:** No, the FROM clause (like RETURNING) is a PostgreSQL extension, and other databases interpret FROM differently.

> the `FROM` and `RETURNING` clauses are PostgreSQL extensions

Source: [pg/sql-update](https://www.postgresql.org/docs/19/sql-update.html#id-1.9.3.184.10)

### q033 (how-to, test)
**Q:** How do I see exactly which cells differ between two versions of the same DataFrame?

**Reference answer:** Use df.compare(df2); equal values show as NaN and fully equal rows/columns are dropped.

> The `Series.compare` and `DataFrame.compare` methods allow you to compare two `DataFrame` or `Series`, respectively, and summarize their differences.

Source: [pandas/merging](https://pandas.pydata.org/docs/user_guide/merging.html#compare)

### q046 (how-to, test)
**Q:** My query is slow. How do I see what plan PostgreSQL chose to run it?

**Reference answer:** Run EXPLAIN on the query to see the plan the planner created.

> You can use the `EXPLAIN` command to see what query plan the planner creates for any query.

Source: [pg/using-explain](https://www.postgresql.org/docs/19/using-explain.html#USING-EXPLAIN)

### q084 (factual, dev)
**Q:** Why can't I drop a table that other objects still use, and how do I force it?

**Reference answer:** PostgreSQL tracks dependencies and refuses to drop objects others depend on; DROP ... CASCADE drops the dependent objects too.

> PostgreSQL makes sure that you cannot drop objects that other objects still depend on.

Source: [pg/ddl-depend](https://www.postgresql.org/docs/19/ddl-depend.html#DDL-DEPEND)

### q068 (factual, dev)
**Q:** Can I find out when a past transaction was committed?

**Reference answer:** Yes, with pg_xact_commit_timestamp(xid), but only if track_commit_timestamp was enabled when the transaction committed.

> They only provide useful data when the track_commit_timestamp configuration option is enabled

Source: [pg/functions-info](https://www.postgresql.org/docs/19/functions-info.html#FUNCTIONS-INFO-COMMIT-TIMESTAMP)

### q004 (factual, test)
**Q:** When I slice rows with .loc['a':'f'], is the row labelled 'f' included?

**Reference answer:** Yes. Label slices with .loc include both the start and the stop label when present in the index.

> **both** the start and the stop are included

Source: [pandas/indexing](https://pandas.pydata.org/docs/user_guide/indexing.html#different-choices-for-indexing)

### q060 (factual, test)
**Q:** Which text values does PostgreSQL accept as true for a boolean column?

**Reference answer:** true, yes, on, 1 (and unique prefixes such as t); false, no, off, 0 for false.

> The datatype input function for type `boolean` accepts these string representations for the “true” state:

Source: [pg/datatype-boolean](https://www.postgresql.org/docs/19/datatype-boolean.html#DATATYPE-BOOLEAN)

### q032 (factual, dev)
**Q:** Does pandas read the date 01/12/2011 as January 12 or December 1?

**Reference answer:** By default (dayfirst=False) January 12th; with dayfirst=True it is December 1st.

> With `dayfirst=False` (default) it will guess "01/12/2011" to be January 12th.

Source: [pandas/io](https://pandas.pydata.org/docs/user_guide/io.html#inferring-datetime-format)

### q007 (how-to, dev)
**Q:** Is there a column-picking method I can use inside a method chain that can also create computed columns?

**Reference answer:** DataFrame.select: it returns the given columns, works in chains, and accepts pd.col expressions or keyword arguments for new columns.

> `DataFrame.select` returns a DataFrame with the specified columns, but as a method it composes naturally in chains

Source: [pandas/dsintro](https://pandas.pydata.org/docs/user_guide/dsintro.html#selecting-columns-in-method-chains)

### q021 (how-to, test)
**Q:** My wide DataFrame wraps over many lines when printed. How do I control how much is printed per line?

**Reference answer:** Set the display.width option, e.g. pd.set_option('display.width', 40) (default 80).

> You can change how much to print on a single row by setting the `display.width` option

Source: [pandas/dsintro](https://pandas.pydata.org/docs/user_guide/dsintro.html#console-display)

### q015 (factual, test)
**Q:** My CSV has values like 'Inf' and '-inf'. What does read_csv turn them into?

**Reference answer:** Positive and negative infinity (np.inf / -np.inf), case-insensitively.

> `inf` like values will be parsed as `np.inf` (positive infinity), and `-inf` as `-np.inf` (negative infinity).

Source: [pandas/io](https://pandas.pydata.org/docs/user_guide/io.html#infinity)

### q089 (multi-evidence, dev)
**Q:** What is the pandas merge option that behaves like SQL's LEFT OUTER JOIN, and what does that join do to unmatched rows in SQL?

**Reference answer:** how='left' (keys from the left frame only); in SQL, left rows with no match get NULLs in the right table's columns.

> Here is a summary of the `how` options and their SQL equivalent names:

Source: [pandas/merging](https://pandas.pydata.org/docs/user_guide/merging.html#merge-types)

> for each row in T1 that does not satisfy the join condition with any row in T2, a joined row is added with null values in columns of T2

Source: [pg/queries-table-expressions](https://www.postgresql.org/docs/19/queries-table-expressions.html#QUERIES-JOIN)

### q090 (multi-evidence, dev)
**Q:** How do I replace missing values with a default, both in pandas and in a PostgreSQL query?

**Reference answer:** pandas: fillna(value); PostgreSQL: COALESCE(column, default).

> `fillna` replaces NA values with non-NA data.

Source: [pandas/missing_data](https://pandas.pydata.org/docs/user_guide/missing_data.html#filling-by-value)

> It is often used to substitute a default value for null values when data is retrieved for display

Source: [pg/functions-conditional](https://www.postgresql.org/docs/19/functions-conditional.html#FUNCTIONS-COALESCE-NVL-IFNULL)

### q094 (unanswerable, dev)
**Q:** How do I build a dashboard in Power BI from a PostgreSQL table?

**Reference answer:** Not covered by these docs.

### q095 (unanswerable, test)
**Q:** How do I train a random forest model on a pandas DataFrame?

**Reference answer:** Not covered by these docs.
