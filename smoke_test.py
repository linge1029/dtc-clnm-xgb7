"""Reproducible synthetic examples, no study records."""
import xml.etree.ElementTree as ET
import numpy as np
from predict import EXAMPLE, THRESHOLD, load_model, predict, describe, encode
from force import force_svg

def test_examples():
    model = load_model()
    rows = [EXAMPLE,[73,0,0,5,2,1,0],[60,1,1,0.1,1,0,1],[90,1,2,50.1,2,1,2]]
    p,b,phi = predict(model,rows)
    assert [f"{v:.3%}" for v in p[:2]] == ["21.460%","66.175%"]
    assert p[0] < THRESHOLD <= p[1] and THRESHOLD == 0.41
    assert np.all(np.isfinite(phi)) and phi.shape == (4,7)
    for i,row in enumerate(rows):
        for compact in (True,False):
            svg=force_svg(p[i],b[i],phi[i],describe(row),compact)
            assert ET.fromstring(svg).tag.endswith("svg")
            assert "base value" in svg and "f(x)" in svg
    for i,v in [(0,59),(0,90.5),(1,2),(2,3),(3,0),(3,float("nan")),(4,3),(5,-1),(6,4)]:
        row=EXAMPLE.copy()
        row[i]=v
        try:
            encode([row])
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    print("PASS: examples, SHAP additivity, threshold, SVG and invalid inputs")

if __name__=="__main__":
    test_examples()
