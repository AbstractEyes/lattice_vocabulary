import geovocab
from geovocab2.shapes.formula import AngleBetweenVectors
from geovocab2.shapes.factory import SimplexFactory


if __name__ == "__main__":
    print("Formulas complete")
    print(AngleBetweenVectors)
    factory = SimplexFactory(k=3, embed_dim=4)
    simplex = factory.build(backend="torch", validate=True)
    print(f"Built simplex: {tuple(simplex.shape)}")
