from dataclasses import replace

import pytest

from globiq_search.understanding import Bound, Request, parse
from globiq_search.eligibility import assess, State
from globiq_search.hybrid import decide, fuse, search
from globiq_search.snapshot import publish, read, nearest

MARKETS = {"Brazil":76, "Egypt":818, "مصر":818}
ROW = dict(entity_id="a", grain="listing", release_id="r", status="active", catalog_visible=True,
           stock="10",moq="5",quantity_increment="2.5",maximum_order_quantity=None,market_code=818,
           unit="KG",price_currency="USD",price_amount="16",price_basis_quantity="2",price_basis_unit="KG")
Q = Request("", "tea", "listing", "listing_search",quantity=Bound("10","KG"))


@pytest.mark.parametrize("text,code", [("020230","020230"),("HS 0202.30","020230"),("LST-000017","LST-000017"),
                                      ("٠٢٠٢٣٠","020230")])
def test_codes(text,code):
    q = parse(text,MARKETS)
    assert q.exact_identifier == code and not q.ambiguity


@pytest.mark.parametrize("text", ["20230","buy 20 coffee","tea under $10","tea from Egypt not from Egypt",
                                   "tea under $10/kg and under $5/kg","tea under 10 per kg",""])
def test_clarify(text):
    assert parse(text, MARKETS).ambiguity


@pytest.mark.parametrize("text",["ISO 9001 certified tea","tea in cartons of 20 kg","trusted supplier",
                                "delivery within 2 days","tea below 8 EUR per kg","tea total $20"])
def test_unsupported(text):
    q = parse(text,MARKETS)
    assert decide(q,[],[],allowed=set()).status == "UNSUPPORTED_CONSTRAINTS"


def test_compound_and_offsets():
    text = "buy 500 kg roasted coffee under $8 per kg not from Brazil"
    q = parse(text,MARKETS)
    assert q.quantity == Bound("500","KG") and q.price == Bound("8","KG","lt","USD")
    assert q.excluded == (76,) and q.semantic_query == "roasted coffee"
    assert not q.ambiguity and not q.unsupported
    assert any(text[a:b].strip() == "500 kg" for k,a,b in q.spans if k=="quantity")
    assert parse(text,MARKETS) == q


def test_arabic_mixed():
    q = parse("عايز ٥٠٠ kg roasted coffee",MARKETS)
    assert q.quantity.value == "500" and q.semantic_query == "roasted coffee"
    assert parse("موردو زيت الزيتون",MARKETS).role == "supplier"
    assert parse("fro en tuna",MARKETS).semantic_query == "fro en tuna"


@pytest.mark.parametrize("value",["0","NaN","-2","1e100",1.1])
def test_invalid_bound(value):
    with pytest.raises(ValueError):
        Bound(value,"KG")


@pytest.mark.parametrize("updates,state",[
    ({},State.ELIGIBLE), (dict(moq="10"),State.ELIGIBLE), (dict(stock="9.99"),State.INELIGIBLE),
    (dict(quantity_increment="3"),State.INELIGIBLE), (dict(quantity_increment=None),State.UNKNOWN),
    (dict(maximum_order_quantity="10"),State.ELIGIBLE), (dict(maximum_order_quantity="9"),State.INELIGIBLE),
    (dict(stock=None),State.UNKNOWN), (dict(status="inactive"),State.INELIGIBLE),
    (dict(status="out_of_stock"),State.INELIGIBLE), (dict(release_id="old"),State.UNKNOWN),
    (dict(unit="L"),State.UNKNOWN), (dict(moq="12"),State.INELIGIBLE)])
def test_eligibility(updates,state):
    assert assess(ROW|updates,Q,"r",authorized=True).state == state


@pytest.mark.parametrize("op,currency,expected",[("lt","USD",State.INELIGIBLE),("le","USD",State.ELIGIBLE),
                                                ("le","EUR",State.UNKNOWN)])
def test_price(op,currency,expected):
    q = replace(Q,price=Bound("8","KG",op,currency))
    assert assess(ROW,q,"r",authorized=True).state == expected


def test_scope():
    assert assess(ROW,Q,"r",authorized=False).state == State.INELIGIBLE
    assert assess(ROW,replace(Q,excluded=(818,)),"r",authorized=True).state == State.INELIGIBLE
    catalog = replace(Q,quantity=None)
    assert assess(ROW|dict(status="out_of_stock"),catalog,"r",authorized=True).state == State.ELIGIBLE
    def rank(text, ids):
        assert ids == {"a"}
        return [("a",1.)]
    assert search(Q,[ROW,ROW|dict(entity_id="b")],"r",{"a"},rank).hits == [("a",1.)]
    assert not search(Q,[ROW],"r",set(),rank).hits


def test_conversions():
    units = {"KG":dict(factor="1",dimension="mass",precision=3),
             "G":dict(factor="0.001",dimension="mass",precision=0)}
    row = ROW|dict(allowed_uoms=["KG","G"])
    q = parse("buy 10000 grams tea under $0.009 per gram",{})
    assert not q.ambiguity and q.unit == "G"
    assert assess(row,q,"r",authorized=True,units=units).state == State.ELIGIBLE
    assert assess(ROW,q,"r",authorized=True,units=units).state != State.ELIGIBLE
    assert assess(row,replace(q,quantity=Bound("10000.1","G")),"r",authorized=True,units=units).state == State.UNKNOWN


def test_numeric_price_is_not_code():
    q = parse("coffee under 1234.50 USD per kg",{})
    assert q.exact_identifier is None and q.price.value == "1234.50"


def test_fusion():
    lex = [("secret",10),("b",1),("a",1)]
    sem = [("a",1),("b",1)]
    for weight in (None, .5):
        assert [i for i,s in fuse(lex,sem,allowed={"a","b"},weight=weight)] == ["a","b"]
    assert fuse(lex,[],allowed=set()) == []
    assert fuse([],sem,allowed={"a"},k=10) == [("a",1/11)]
    assert decide(Q,[],[],allowed={"a"}).status == "NO_MATCH"
    assert decide(Q,[],[("a",.4)],allowed={"a"},threshold=.5).status == "NO_MATCH"


def test_identifier_routing():
    row = dict(entity_id="a", entity_code="020230",grain="product",release_id="r")
    assert search(parse("020230",{}),[row],"r",{"a"},None,None).hits == [("a",1.)]
    assert not search(parse("020231",{}),[row],"r",{"a"},None,None).hits


def test_snapshot(tmp_path):
    spec = dict(representation="B",dimension=2,document_prefix="passage: ",revision="v1")
    a = dict(entity_id="a",release_id="r",text_B="one")
    b = a|dict(entity_id="b")
    seen = []
    def encode(texts):
        seen.extend(texts)
        return [[1,0] for _ in texts]
    publish(tmp_path,[b,a],"r",spec,encode)
    old = read(tmp_path,"r",spec)
    assert seen == ["passage: one"]
    assert nearest(old,[1,0],{"a","b"},limit=1,offset=1) == [("b",1.)]
    assert nearest(old,[1,0],{"b"}) == [("b",1.)]
    with pytest.raises(ValueError):
        publish(tmp_path,[a,a],"r",spec,encode)
    with pytest.raises(ValueError):
        read(tmp_path,"r",spec|dict(revision="v2"))
    assert read(tmp_path,"r",spec) == old
    publish(tmp_path,[b|dict(text_B="two"),a|dict(entity_id="c")],"r",spec,encode,old)
    new = read(tmp_path,"r",spec)
    assert set(new["ids"]) == {"b","c"} and seen[-1:] == ["passage: two"]
    publish(tmp_path,[],"r",spec,encode)
    assert nearest(read(tmp_path,"r",spec),[1,0],{"a"}) == []
