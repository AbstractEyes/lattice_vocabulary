def test_import():
    import geovocab
    import geovocab2
    assert hasattr(geovocab, "GeometricVocab")
    assert hasattr(geovocab, "PretrainedGeometricVocab")
    assert hasattr(geovocab2, "shapes")
    assert hasattr(geovocab2, "fusion")


if __name__ == "__main__":
    test_import()
    print("Import test passed.")
