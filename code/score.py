import pandas as pd
import argparse
import sys

# Define the constants for the evaluation
N_QUERIES = 50
MAX_SCORE_PER_QUERY = 3
MAX_POSSIBLE_POINTS = N_QUERIES * MAX_SCORE_PER_QUERY  # 150

def calculate_factuality_score(file_path, score_column_name="Factuality (0-3)"):
    """
    Calculates the Aggregate Factuality Score (Factuality_avg) from a CSV file
    containing manually annotated per-query scores F(q).

    The score is calculated as: Sum(F(q)) / Max_Possible_Points (150).

    Args:
        file_path (str): Path to the CSV file containing the annotated results.
        score_column_name (str): The name of the column that holds the
                                 manually assigned Factuality score (0-3).

    Returns:
        float: The calculated Average Normalized Score (Factuality_avg).
        int: The total factual points awarded (Sum of F(q)).
    """
    try:
        # Load the annotated results file
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Annotated results file not found at '{file_path}'", file=sys.stderr)
        return None, None
    except Exception as e:
        print(f"Error loading file: {e}", file=sys.stderr)
        return None, None

    # Check for the required score column
    if score_column_name not in df.columns:
        print(f"Error: Score column '{score_column_name}' not found in the file.", file=sys.stderr)
        print("Available columns:", df.columns.tolist(), file=sys.stderr)
        return None, None

    # Ensure the score column is numeric
    try:
        factual_points = df[score_column_name].sum()
    except Exception as e:
        print(f"Error summing scores: Ensure column '{score_column_name}' contains only numbers. Error: {e}", file=sys.stderr)
        return None, None

    # Calculate the final score
    factuality_avg = factual_points / MAX_POSSIBLE_POINTS
    
    return factuality_avg, factual_points

def main():
    parser = argparse.ArgumentParser(
        description="Calculate the Aggregate Factuality Score (Factuality_avg) from human-annotated results."
    )
    parser.add_argument(
        "annotated_results_file",
        help="Path to the CSV file containing the manual evaluation scores."
    )
    parser.add_argument(
        "--column",
        default="Factuality (0-3)",
        help="Name of the column containing the per-query factuality score F(q). (Default: 'Factuality (0-3)')"
    )

    args = parser.parse_args()

    factuality_avg, factual_points = calculate_factuality_score(
        args.annotated_results_file,
        args.column
    )

    if factuality_avg is not None:
        print(f"\n--- Cadence Retrieval Score ---")
        print(f"File Processed: {args.annotated_results_file}")
        print(f"Total Queries Evaluated: {N_QUERIES}")
        print(f"Total Possible Points: {MAX_POSSIBLE_POINTS}")
        print("-" * 35)
        print(f"Total Factual Points Awarded (Sum of F(q)): {factual_points:.0f}")
        print(f"Average Normalized Score (Factuality_avg): {factuality_avg:.4f}")
        
        # Calculate the average number of correct songs
        avg_correct_songs = factuality_avg * MAX_SCORE_PER_QUERY
        print(f"Interpretation: On average, {avg_correct_songs:.2f} of the top-3 songs were factually appropriate.")

if __name__ == "__main__":
    main()