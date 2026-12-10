from ragscratch.chunking import split_sections
from ragscratch.load import pandas_rst, postgres_html, slugify

RST = """.. _demo:

{{ header }}

*****
Title
*****

Intro with :meth:`~DataFrame.groupby` and ``df.x`` and a wrapped :ref:`link text
<somewhere>`.

Section one
-----------

.. ipython:: python
   :suppress:

   import secret_setup

.. ipython:: python

   df.groupby("a").sum()

.. note::

   Be careful.

.. versionadded:: 2.0

Sub
~~~

.. csv-table:: My table
   :header: "a", "b"

   1, 2
"""


def test_rst_convert():
    md, titles = pandas_rst.convert(RST)
    assert titles == ["Title", "Section one", "Sub"]
    assert [s.path for s in split_sections(md)] == ["Title", "Title > Section one", "Title > Section one > Sub"]
    assert "`groupby`" in md and "`df.x`" in md and "link text" in md and "<somewhere>" not in md
    assert "secret_setup" not in md  # :suppress: blocks are hidden in the real docs too
    assert '```python\ndf.groupby("a").sum()\n```' in md
    assert "**Note:**" in md and "Be careful." in md
    assert "**New in version 2.0:**" in md
    assert "Table: My table" in md and "a | b" in md and "1 | 2" in md
    assert "{{" not in md and ".. " not in md


HTML = """<html><body><div class="navheader">Prev Next</div>
<div id="docContent">
<div class="navheader"><table><tr><td>Prev</td></tr></table></div>
<div class="sect1"><h2 class="title">7.8.&nbsp;WITH Queries <a href="#QUERIES-WITH" class="id_link">#</a></h2>
<div class="toc"><dl><dt>7.8.1 junk</dt></dl></div>
<p>Use <code class="literal">WITH</code>   to   write
 queries.</p>
<pre class="programlisting">WITH t AS (
    SELECT 1
)
SELECT * FROM t;</pre>
<div class="note"><h3 class="title">Note</h3><p>Careful.</p></div>
<div class="sect2"><h3 class="title">7.8.1.&nbsp;Recursive <a href="#QUERIES-WITH-RECURSIVE" class="id_link">#</a></h3>
<table><tr><td class="func_table_entry"><p class="func_signature"><code>f</code>(x) &#8594; int</p><p>Does f.</p></td></tr></table>
</div></div>
<div class="navfooter">Prev Next</div>
</div>
<div id="docComments"><h2>Submit correction</h2></div>
</body></html>"""


def test_html_convert():
    md, anchors = postgres_html.convert(HTML)
    assert anchors == [("7.8. WITH Queries", "QUERIES-WITH", 1), ("7.8.1. Recursive", "QUERIES-WITH-RECURSIVE", 2)]
    assert md.startswith("# 7.8. WITH Queries")
    assert "Use `WITH` to write queries." in md
    assert "```sql\nWITH t AS (\n    SELECT 1\n)\nSELECT * FROM t;\n```" in md  # indentation kept
    assert "**Note:**\n\nCareful." in md
    assert "`f`(x) → int\nDoes f." in md  # one table row stays one paragraph
    for junk in ("Prev", "junk", "Submit correction", "#\n"):
        assert junk not in md


def test_slugify():
    assert slugify("Group by: split-apply-combine") == "group-by-split-apply-combine"
