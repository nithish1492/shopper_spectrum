"""Train the Shopper Spectrum models from a CSV/XLSX file."""
import argparse
import joblib
from pathlib import Path
from .pipeline import build_bundle

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True,help="Path to retail transaction CSV or Excel file")
    parser.add_argument("--output",default="artifacts/shopper_spectrum_model.joblib")
    args=parser.parse_args()
    bundle=build_bundle(args.input)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":bundle.model,"scaler":bundle.scaler,"rfm":bundle.rfm,"evaluation":bundle.evaluation,"product_names":bundle.product_names,"product_matrix":bundle.product_matrix,"product_index":bundle.product_index,"latest_date":bundle.latest_date},args.output)
    print(f"Saved model bundle: {args.output}")
    print(f"Customers={len(bundle.rfm):,}; products={len(bundle.product_names):,}; clusters={bundle.model.n_clusters}")
    print(bundle.evaluation.to_string(index=False))
if __name__=="__main__": main()
