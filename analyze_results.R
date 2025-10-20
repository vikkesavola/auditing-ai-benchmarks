# MMMU Per-Question Accuracy Analysis
# Merges per-model accuracy files and filters by difficulty

library(dplyr)
library(readr)
library(tidyr)

# Configuration
RESULTS_DIR <- "./results"  # Directory containing the per-model CSV files
OUTPUT_FILE <- "./results/merged_question_analysis.csv"
FILTERED_OUTPUT <- "./results/filtered_questions.csv"

# Accuracy thresholds for filtering
MIN_ACCURACY <- 0.00  # 50%
MAX_ACCURACY <- 0.50  # 70%

# Read the three model files
cat("Reading per-model accuracy files...\n")

gpt_data <- read_csv(file.path(RESULTS_DIR, "per_question_accuracy_gpt-5.csv"))
gemini_data <- read_csv(file.path(RESULTS_DIR, "per_question_accuracy_gemini-2.5-flash.csv"))
claude_data <- read_csv(file.path(RESULTS_DIR, "per_question_accuracy_claude-sonnet-4-5-20250929.csv"))

# Rename columns to include model name
gpt_data <- gpt_data %>%
  rename(
    gpt_num_runs = num_runs,
    gpt_correct = correct,
    gpt_accuracy = accuracy
  )

gemini_data <- gemini_data %>%
  rename(
    gemini_num_runs = num_runs,
    gemini_correct = correct,
    gemini_accuracy = accuracy
  )

claude_data <- claude_data %>%
  rename(
    claude_num_runs = num_runs,
    claude_correct = correct,
    claude_accuracy = accuracy
  )

# Merge all three datasets by question id
cat("Merging datasets...\n")
merged_data <- gpt_data %>%
  full_join(gemini_data, by = "id") %>%
  full_join(claude_data, by = "id")

# Calculate overall statistics
cat("Computing overall statistics...\n")
merged_data <- merged_data %>%
  mutate(
    # Total runs across all models
    total_runs = coalesce(gpt_num_runs, 0) + 
      coalesce(gemini_num_runs, 0) + 
      coalesce(claude_num_runs, 0),
    
    # Total correct across all models
    total_correct = coalesce(gpt_correct, 0) + 
      coalesce(gemini_correct, 0) + 
      coalesce(claude_correct, 0),
    
    # Overall accuracy across all models
    overall_accuracy = if_else(total_runs > 0, 
                               total_correct / total_runs, 
                               NA_real_),
    
    # Average accuracy across models (only counting models that have data)
    avg_model_accuracy = rowMeans(
      select(., gpt_accuracy, gemini_accuracy, claude_accuracy), 
      na.rm = TRUE
    ),
    
    # Number of models that have data for this question
    num_models = (!is.na(gpt_accuracy)) + 
      (!is.na(gemini_accuracy)) + 
      (!is.na(claude_accuracy)),
    
    # Standard deviation of accuracies across models
    accuracy_sd = apply(
      select(., gpt_accuracy, gemini_accuracy, claude_accuracy), 
      1, 
      sd, 
      na.rm = TRUE
    )
  ) %>%
  # Round the calculated fields
  mutate(
    overall_accuracy = round(overall_accuracy, 3),
    avg_model_accuracy = round(avg_model_accuracy, 3),
    accuracy_sd = round(accuracy_sd, 3)
  )

# Reorder columns for better readability
merged_data <- merged_data %>%
  select(
    id,
    overall_accuracy,
    avg_model_accuracy,
    accuracy_sd,
    num_models,
    total_runs,
    total_correct,
    gpt_accuracy, gpt_num_runs, gpt_correct,
    gemini_accuracy, gemini_num_runs, gemini_correct,
    claude_accuracy, claude_num_runs, claude_correct
  )

# Save merged data
cat("Saving merged data...\n")
write_csv(merged_data, OUTPUT_FILE)
cat(sprintf("Saved merged data to: %s\n", OUTPUT_FILE))

# Filter questions by accuracy threshold
cat("\nFiltering questions by difficulty (All Models in Range)...\n")
filtered_data <- merged_data %>%
  filter(
    # Must have data from all 3 models to apply this strict per-model filter
    num_models == 3,
    
    # Check if GPT accuracy is within the bounds
    gpt_accuracy >= MIN_ACCURACY,
    gpt_accuracy <= MAX_ACCURACY,
    
    # Check if Gemini accuracy is within the bounds
    gemini_accuracy >= MIN_ACCURACY,
    gemini_accuracy <= MAX_ACCURACY,
    
    # Check if Claude accuracy is within the bounds
    claude_accuracy >= MIN_ACCURACY,
    claude_accuracy <= MAX_ACCURACY
  ) %>%
  arrange(overall_accuracy)

# Save filtered data
write_csv(filtered_data, FILTERED_OUTPUT)
cat(sprintf("Saved filtered questions to: %s\n", FILTERED_OUTPUT))

# Print summary statistics
cat("\n=== SUMMARY STATISTICS ===\n")
cat(sprintf("Total questions: %d\n", nrow(merged_data)))
cat(sprintf("Questions with data from all 3 models: %d\n", 
            sum(merged_data$num_models == 3, na.rm = TRUE)))
cat(sprintf("Questions in target range (%.0f%%-%.0f%%) for ALL models: %d\n", 
            MIN_ACCURACY * 100, MAX_ACCURACY * 100, nrow(filtered_data)))

cat("\nOverall accuracy distribution:\n")
print(summary(merged_data$overall_accuracy))

cat("\nFiltered questions accuracy distribution:\n")
print(summary(filtered_data$overall_accuracy))

# Additional analysis: per-model statistics
cat("\n=== PER-MODEL STATISTICS ===\n")
cat(sprintf("GPT - Mean accuracy: %.3f, Questions: %d\n",
            mean(merged_data$gpt_accuracy, na.rm = TRUE),
            sum(!is.na(merged_data$gpt_accuracy))))
cat(sprintf("Gemini - Mean accuracy: %.3f, Questions: %d\n",
            mean(merged_data$gemini_accuracy, na.rm = TRUE),
            sum(!is.na(merged_data$gemini_accuracy))))
cat(sprintf("Claude - Mean accuracy: %.3f, Questions: %d\n",
            mean(merged_data$claude_accuracy, na.rm = TRUE),
            sum(!is.na(merged_data$claude_accuracy))))

# Show examples of filtered questions
cat("\n=== SAMPLE FILTERED QUESTIONS ===\n")
cat("First 10 questions in target difficulty range:\n")
print(head(filtered_data %>% select(id, overall_accuracy, gpt_accuracy, 
                                    gemini_accuracy, claude_accuracy), 10))

cat("\nScript completed successfully!\n")