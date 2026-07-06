# ============================================================
#   AI Recommendation System
#   Method  : Content-Based Filtering (TF-IDF + Cosine Similarity)
#   Author  : Beginner-Friendly Python Project
#   Python  : 3.8+
# ============================================================

import pandas as pd                                      # for loading and handling the CSV dataset
from sklearn.feature_extraction.text import TfidfVectorizer  # converts text into numerical vectors
from sklearn.metrics.pairwise import cosine_similarity   # measures similarity between vectors


# ────────────────────────────────────────────────────────────
# FUNCTION 1 – Load the course dataset from a CSV file
# ────────────────────────────────────────────────────────────
def load_dataset(filepath="courses.csv"):
    """
    Reads the courses.csv file and returns a pandas DataFrame.
    Exits the program with a helpful message if the file is missing.
    """
    try:
        df = pd.read_csv(filepath)                       # read CSV into a DataFrame
        print(f"[INFO] Dataset loaded successfully — {len(df)} courses found.\n")
        return df
    except FileNotFoundError:
        print(f"[ERROR] '{filepath}' not found.")
        print("        Make sure courses.csv is in the same folder as main.py.")
        exit(1)                                          # stop the program gracefully


# ────────────────────────────────────────────────────────────
# FUNCTION 2 – Get and validate the user's interests
# ────────────────────────────────────────────────────────────
def get_user_interests():
    """
    Asks the user to type their interests and validates the input.
    Returns a clean, lowercase string of interests.
    """
    print("─" * 55)
    print("  🎯  AI Course Recommendation System")
    print("─" * 55)
    print("Enter your interests (e.g. Python, AI, Data Science)")
    print("You can enter multiple interests separated by commas.\n")

    while True:                                          # keep asking until valid input is given
        user_input = input("Your interests: ").strip()  # remove leading/trailing spaces

        # Check if the input is empty
        if not user_input:
            print("[WARNING] Input cannot be empty. Please enter at least one interest.\n")
            continue

        # Check if the input contains only spaces or special characters
        cleaned = user_input.replace(",", " ").strip()
        if not cleaned:
            print("[WARNING] Please enter meaningful interests (e.g. Python, Machine Learning).\n")
            continue

        # Valid input — convert to lowercase for consistent matching
        return cleaned.lower()


# ────────────────────────────────────────────────────────────
# FUNCTION 3 – Build TF-IDF vectors for all course skills
# ────────────────────────────────────────────────────────────
def build_tfidf_matrix(df):
    """
    Uses TfidfVectorizer to convert the 'Skills' column of all courses
    into a numerical matrix. Each row = one course, each column = one word.

    TF-IDF stands for:
      TF  (Term Frequency)     – how often a word appears in a course
      IDF (Inverse Doc Freq.)  – how rare/important that word is overall
    """
    vectorizer = TfidfVectorizer()                       # create the vectorizer object

    # Fit and transform the Skills column into a TF-IDF matrix
    tfidf_matrix = vectorizer.fit_transform(df["Skills"])

    return vectorizer, tfidf_matrix                      # return both for later use


# ────────────────────────────────────────────────────────────
# FUNCTION 4 – Compute similarity between user input & courses
# ────────────────────────────────────────────────────────────
def compute_similarity(user_interests, vectorizer, tfidf_matrix):
    """
    Converts the user's interests into a TF-IDF vector using the SAME
    vectorizer that was fitted on the course skills.

    Then computes cosine similarity between the user vector and
    every course vector.

    Cosine Similarity score:
      1.0  → perfect match
      0.0  → no similarity
    """
    # Transform user interests using the already-fitted vectorizer
    # (we use transform, NOT fit_transform, so the vocabulary stays the same)
    user_vector = vectorizer.transform([user_interests])

    # Calculate similarity scores between user vector and all course vectors
    # Result shape: (1, number_of_courses)
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix)

    # Flatten from 2D array to a simple 1D list for easier use
    return similarity_scores.flatten()


# ────────────────────────────────────────────────────────────
# FUNCTION 5 – Display the Top 5 recommended courses
# ────────────────────────────────────────────────────────────
def display_recommendations(df, similarity_scores, top_n=5):
    """
    Sorts the courses by similarity score in descending order
    and prints the Top 5 recommendations.

    Prints a friendly message if nothing relevant is found.
    """
    # Add similarity scores as a new column to the DataFrame
    df = df.copy()                                       # avoid modifying the original
    df["Similarity Score"] = similarity_scores

    # Sort courses from highest to lowest similarity score
    ranked_df = df.sort_values(by="Similarity Score", ascending=False)

    # Keep only courses with a similarity score greater than 0
    relevant_df = ranked_df[ranked_df["Similarity Score"] > 0]

    print("\n" + "─" * 55)

    # Check if any relevant courses were found
    if relevant_df.empty:
        print("  😔  No matching courses found for your interests.")
        print("  💡  Try broader terms like: python, ai, web, data")
        print("─" * 55)
        return

    # Pick the top N results
    top_courses = relevant_df.head(top_n)

    print(f"  🏆  Top {len(top_courses)} Recommended Courses for You")
    print("─" * 55)

    # Print each recommended course with its details
    for rank, (_, row) in enumerate(top_courses.iterrows(), start=1):
        score_percent = row["Similarity Score"] * 100    # convert to percentage
        print(f"\n  #{rank}  {row['Course Name']}")
        print(f"       Category : {row['Category']}")
        print(f"       Match    : {score_percent:.1f} %")

    print("\n" + "─" * 55)
    print("  ✅  Recommendation complete! Happy Learning 🚀")
    print("─" * 55)


# ────────────────────────────────────────────────────────────
# FUNCTION 6 – Ask the user if they want another recommendation
# ────────────────────────────────────────────────────────────
def ask_to_continue():
    """
    Prompts the user to search again or exit the program.
    Returns True to continue, False to exit.
    """
    print()
    choice = input("Would you like to search again? (yes / no): ").strip().lower()
    return choice in ("yes", "y")


# ────────────────────────────────────────────────────────────
# MAIN – Entry point of the program
# ────────────────────────────────────────────────────────────
def main():
    print()
    print("=" * 55)
    print("   Welcome to the AI Course Recommendation System")
    print("=" * 55)

    # Step 1 – Load the dataset once (reused for every search)
    df = load_dataset("courses.csv")

    # Step 2 – Build the TF-IDF matrix once from course skills
    vectorizer, tfidf_matrix = build_tfidf_matrix(df)

    # Step 3 – Main loop: allow multiple searches in one session
    while True:
        # Get validated interests from the user
        user_interests = get_user_interests()

        # Compute how similar each course is to the user's interests
        similarity_scores = compute_similarity(user_interests, vectorizer, tfidf_matrix)

        # Show the top 5 most relevant courses
        display_recommendations(df, similarity_scores, top_n=5)

        # Ask if the user wants to search again
        if not ask_to_continue():
            print("\n  👋  Thank you for using the AI Recommendation System. Goodbye!\n")
            break


# Run the program only when this file is executed directly
if __name__ == "__main__":
    main()
