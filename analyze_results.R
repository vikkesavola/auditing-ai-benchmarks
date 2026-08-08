# Merges per-model per-question accuracy files and filters down to the
# hardest items by difficulty band.
#
# Usage: Rscript analyze_results.R [mode] [min_accuracy] [max_accuracy]
#   mode "per-model" (default): keep questions where EVERY model's own
#     accuracy falls in [min, max].
#   mode "overall": keep questions where the pooled accuracy across all
#     three models falls in [min, max].
# Example: Rscript analyze_results.R overall 0.50 0.70

library(dplyr)
library(readr)

args <- commandArgs(trailingOnly = TRUE)
MODE <- if (length(args) >= 1) args[1] else "per-model"
MIN_ACCURACY <- if (length(args) >= 2) as.numeric(args[2]) else 0.00
MAX_ACCURACY <- if (length(args) >= 3) as.numeric(args[3]) else 0.50

RESULTS_DIR <- "./results"
OUTPUT_FILE <- file.path(RESULTS_DIR, "merged_question_analysis.csv")
FILTERED_OUTPUT <- file.path(RESULTS_DIR, "filtered_questions.csv")

cat("Reading per-model accuracy files...\n")
gpt_data <- read_csv(file.path(RESULTS_DIR, "per_question_accuracy_gpt-5.csv")) %>%
  rename(gpt_num_runs = num_runs, gpt_correct = correct, gpt_accuracy = accuracy)
gemini_data <- read_csv(file.path(RESULTS_DIR, "per_question_accuracy_gemini-2.5-flash.csv")) %>%
  rename(gemini_num_runs = num_runs, gemini_correct = correct, gemini_accuracy = accuracy)
claude_data <- read_csv(file.path(RESULTS_DIR, "per_question_accuracy_claude-sonnet-4-5-20250929.csv")) %>%
  rename(claude_num_runs = num_runs, claude_correct = correct, claude_accuracy = accuracy)

cat("Merging datasets...\n")
merged_data <- gpt_data %>%
  full_join(gemini_data, by = "id") %>%
  full_join(claude_data, by = "id") %>%
  mutate(
    total_runs = coalesce(gpt_num_runs, 0) + coalesce(gemini_num_runs, 0) + coalesce(claude_num_runs, 0),
    total_correct = coalesce(gpt_correct, 0) + coalesce(gemini_correct, 0) + coalesce(claude_correct, 0),
    overall_accuracy = if_else(total_runs > 0, total_correct / total_runs, NA_real_),
    avg_model_accuracy = rowMeans(select(., gpt_accuracy, gemini_accuracy, claude_accuracy), na.rm = TRUE),
    num_models = (!is.na(gpt_accuracy)) + (!is.na(gemini_accuracy)) + (!is.na(claude_accuracy)),
    accuracy_sd = apply(select(., gpt_accuracy, gemini_accuracy, claude_accuracy), 1, sd, na.rm = TRUE),
    overall_accuracy = round(overall_accuracy, 3),
    avg_model_accuracy = round(avg_model_accuracy, 3),
    accuracy_sd = round(accuracy_sd, 3)
  ) %>%
  select(
    id, overall_accuracy, avg_model_accuracy, accuracy_sd, num_models, total_runs, total_correct,
    gpt_accuracy, gpt_num_runs, gpt_correct,
    gemini_accuracy, gemini_num_runs, gemini_correct,
    claude_accuracy, claude_num_runs, claude_correct
  )

cat("Saving merged data...\n")
write_csv(merged_data, OUTPUT_FILE)
cat(sprintf("Saved merged data to: %s\n", OUTPUT_FILE))

cat(sprintf("\nFiltering questions by difficulty (mode = %s)...\n", MODE))
filtered_data <- if (MODE == "overall") {
  merged_data %>%
    filter(!is.na(overall_accuracy), overall_accuracy >= MIN_ACCURACY, overall_accuracy <= MAX_ACCURACY) %>%
    arrange(overall_accuracy)
} else {
  merged_data %>%
    filter(
      num_models == 3,
      gpt_accuracy >= MIN_ACCURACY, gpt_accuracy <= MAX_ACCURACY,
      gemini_accuracy >= MIN_ACCURACY, gemini_accuracy <= MAX_ACCURACY,
      claude_accuracy >= MIN_ACCURACY, claude_accuracy <= MAX_ACCURACY
    ) %>%
    arrange(overall_accuracy)
}

# Semicolon-delimited: this is the format remove_questions_from_csv.py expects.
write_delim(filtered_data, FILTERED_OUTPUT, delim = ";")
cat(sprintf("Saved filtered questions to: %s\n", FILTERED_OUTPUT))

cat("\n=== SUMMARY STATISTICS ===\n")
cat(sprintf("Total questions: %d\n", nrow(merged_data)))
cat(sprintf("Questions with data from all 3 models: %d\n",
            sum(merged_data$num_models == 3, na.rm = TRUE)))
cat(sprintf("Questions in target range (%.0f%%-%.0f%%): %d\n",
            MIN_ACCURACY * 100, MAX_ACCURACY * 100, nrow(filtered_data)))

cat("\nOverall accuracy distribution:\n")
print(summary(merged_data$overall_accuracy))
cat("\nFiltered questions accuracy distribution:\n")
print(summary(filtered_data$overall_accuracy))

cat("\n=== PER-MODEL STATISTICS ===\n")
labels <- c(gpt = "GPT", gemini = "Gemini", claude = "Claude")
for (model in names(labels)) {
  accuracy_col <- merged_data[[paste0(model, "_accuracy")]]
  cat(sprintf("%s - Mean accuracy: %.3f, Questions: %d\n",
              labels[[model]], mean(accuracy_col, na.rm = TRUE), sum(!is.na(accuracy_col))))
}

cat("\n=== SAMPLE FILTERED QUESTIONS ===\n")
cat("First 10 questions in target difficulty range:\n")
print(head(filtered_data %>% select(id, overall_accuracy, gpt_accuracy, gemini_accuracy, claude_accuracy), 10))

cat("\nScript completed successfully!\n")
