SA1
================
Emmanuel Fe Benito
2026-03-15

# Unit 1: R for Data Mining

## 1. Intro to Modern Data Mining

``` r
df <- read.csv("C:/Users/Emmanuel/Downloads/customer_churn.csv")

dim(df)
```

    ## [1] 10000    12

``` r
str(df)
```

    ## 'data.frame':    10000 obs. of  12 variables:
    ##  $ CustomerID     : chr  "CUST00001" "CUST00002" "CUST00003" "CUST00004" ...
    ##  $ Gender         : chr  "Male" "Male" "Male" "Female" ...
    ##  $ SeniorCitizen  : int  0 0 0 0 0 0 0 0 0 0 ...
    ##  $ Partner        : chr  "No" "No" "Yes" "Yes" ...
    ##  $ Dependents     : chr  "No" "No" "No" "Yes" ...
    ##  $ Tenure         : int  65 26 54 70 53 45 35 20 48 33 ...
    ##  $ PhoneService   : chr  "Yes" "Yes" "Yes" "Yes" ...
    ##  $ InternetService: chr  "Fiber optic" "Fiber optic" "Fiber optic" "DSL" ...
    ##  $ Contract       : chr  "Month-to-month" "Month-to-month" "Month-to-month" "One year" ...
    ##  $ MonthlyCharges : num  20 65.1 49.4 31.2 103.9 ...
    ##  $ TotalCharges   : num  1303 1694 2667 2183 5505 ...
    ##  $ Churn          : chr  "No" "No" "No" "No" ...

``` r
colSums(is.na(df))
```

    ##      CustomerID          Gender   SeniorCitizen         Partner      Dependents 
    ##               0               0               0               0               0 
    ##          Tenure    PhoneService InternetService        Contract  MonthlyCharges 
    ##               0               0               0               0               0 
    ##    TotalCharges           Churn 
    ##               0               0

Data mining is important for this dataset as it allows for the company
in charge of this dataset to make informed decisions based on patterns
that can be found or maybe even hidden in this dataset that can only be
uncovered and interpreted through data mining.

## 2. Data Visualization

``` r
ggplot(df, aes(x = Churn, y = Tenure, fill = Churn)) +
  geom_boxplot() +
  labs(title = "Customer Tenure by Churn Status", x = "Churn", y = "Tenure (Months)") +
  theme_minimal()
```

![](SA1_files/figure-gfm/2-1.png)<!-- -->

``` r
ggplot(df, aes(x = MonthlyCharges, fill = Churn)) +
  geom_density(alpha = 0.5) +
  labs(title = "Density of Monthly Charges by Churn", x = "Monthly Charges") +
  theme_minimal()
```

![](SA1_files/figure-gfm/2-2.png)<!-- -->

``` r
ggplot(df, aes(x = Contract, fill = Churn)) +
  geom_bar(position = "fill") +
  labs(title = "Proportion of Churn by Contract Type", y = "Proportion", x = "Contract Type") +
  theme_minimal()
```

![](SA1_files/figure-gfm/2-3.png)<!-- -->

### Intepretation:

Customer Tenure by Churn Status:

- Since the boxplots are virtually identical it shows that a customer’s
  tenure has no bearing on whether or not they had churned.

Density of Monthly Charges by Churn:

- The same can be said for the density plot as well as there isn’t a
  noticeable pattern or deviation between whether or not customers
  churned and its effects on Monthly Charges.

Proportion of Churn by Contract Type:

- For the bar graph it seems that the Contract Type seemingly has no
  bearing on whether or not customers churn as the customers churn at
  the same rate irregardless of contract type.

## 3. Data Transformation

``` r
df <- df %>% select(-CustomerID)

df <- df %>% drop_na() 

categorical_cols <- c("Gender", "SeniorCitizen", "Partner", "Dependents", 
                      "PhoneService", "InternetService", "Contract", "Churn")

df <- df %>% mutate(across(all_of(categorical_cols), as.factor))

preProcValues <- preProcess(df %>% select(Tenure, MonthlyCharges, TotalCharges), method = c("center", "scale"))
df_scaled <- predict(preProcValues, df)
```

## 4. Data Wrangling

``` r
Q3 <- quantile(df_scaled$TotalCharges, 0.75)
IQR <- IQR(df_scaled$TotalCharges)
df_filtered <- df_scaled %>% filter(TotalCharges <= (Q3 + 1.5 * IQR))

df_filtered <- df_filtered %>%
  mutate(AvgChargePerMonth = TotalCharges / (Tenure + 1))
```

## 5. Review

Based on this exploratory data analysis process, it can be seen that
based on the plots that customers churn irregardless of their monthly
charges, their tenure, and their contract types. This means that their
is clear lack of correlation to a customer churning to the usual
suspects for churning in this dataset. After which some data
transformation and wrangling was in order, allowing a cleaner and more
structured dataset which should prevent errors and incorrect data from
affecting future data analysis. Alongside this a new derived variable
was created The Average Charge per Month, in order to help with the
predictive modeling later on.

# Unit 2: Tuning Predictive Models

## 6. Model Complexity

``` r
tree_model <- rpart(Churn ~ ., data = df_filtered, method = "class")
rpart.plot(tree_model, main="Decision Tree for Churn")
```

![](SA1_files/figure-gfm/21-1.png)<!-- -->

``` r
log_model <- glm(Churn ~ ., data = df_filtered, family = "binomial")
```

Typically, decision trees can become highly complex, while logistic
regression provides a simpler, more rigid linear boundary. However, our
decision tree plot reveals a “root-only” tree (no splits were made).
Because our Unit 1 showed a lack of correlation between the typical
predictors and the target variable, the algorithm could not find any
feature with enough information gain to justify a split. Consequently,
the model’s complexity is practically zero; it simply predicts the
majority class (“No” churn) for 100% of the observations. In this case
the usual trade-offs don’t exists at least for this dataset
specifically.

## 7. Bias-Variance Trade-Off

The bias-variance trade-off describes the balance between a model’s
ability to capture the underlying pattern in the data (bias) and its
sensitivity to noise in the training set (variance).

- **High Bias (Underfitting):** A model that is too simple. In our case,
  the decision tree exhibited extreme high bias by failing to split at
  all, simply predicting the majority class (“No”). It ignored the
  features entirely.

- **High Variance (Overfitting):** A model that is too complex. If we
  forced our decision tree to grow deep and memorize this random
  dataset, it would have high variance and perform terribly on new,
  unseen data.

Because our dataset lacks a strong signal (correlation between
predictors and churn), our models will naturally gravitate toward high
bias (underfitting) to avoid memorizing pure noise.

## 8. Cross-Validation and 9. Classification

``` r
train_control <- trainControl(method = "cv", number = 10, 
                              summaryFunction = twoClassSummary, 
                              classProbs = TRUE, 
                              savePredictions = TRUE)

set.seed(123)
rf_grid <- expand.grid(mtry = c(2, 4, 6))

rf_model <- train(Churn ~ ., data = df_filtered, 
                  method = "rf", 
                  trControl = train_control, 
                  tuneGrid = rf_grid,
                  metric = "ROC") 

print(rf_model)
```

    ## Random Forest 
    ## 
    ## 9928 samples
    ##   11 predictor
    ##    2 classes: 'No', 'Yes' 
    ## 
    ## No pre-processing
    ## Resampling: Cross-Validated (10 fold) 
    ## Summary of sample sizes: 8935, 8935, 8935, 8936, 8935, 8936, ... 
    ## Resampling results across tuning parameters:
    ## 
    ##   mtry  ROC        Sens       Spec      
    ##   2     0.4881820  1.0000000  0.00000000
    ##   4     0.4863490  0.9626904  0.03381936
    ##   6     0.4817087  0.9369893  0.05054248
    ## 
    ## ROC was used to select the optimal model using the largest value.
    ## The final value used for the model was mtry = 2.

``` r
confusionMatrix(rf_model)
```

    ## Cross-Validated (10 fold) Confusion Matrix 
    ## 
    ## (entries are percentual average cell counts across resamples)
    ##  
    ##           Reference
    ## Prediction   No  Yes
    ##        No  72.9 27.1
    ##        Yes  0.0  0.0
    ##                             
    ##  Accuracy (average) : 0.7289

Interpretation of Model Performance:

- Accuracy: The model achieved an accuracy of exactly 72.89%. While this
  might seem acceptable at first glance, a look at the confusion matrix
  reveals the truth: the model predicted “No” for 100% of the
  observations. This accuracy simply mirrors the baseline majority class
  distribution (72.9% of customers in the dataset did not churn).

- Precision: Because the model never actually predicted a single “Yes”
  (Prediction ‘Yes’ row is 0.0 across the board), the precision for
  predicting churn is 0%.

- Recall: The model’s ability to identify actual churners is 0% (shown
  in the tuning results as a Specificity of 0.0000000 for the winning
  mtry = 2 model). It successfully identified absolutely zero of the
  churning customers.

- F1-Score: Because both our Precision and Recall for the churn class
  are 0, our F1-score is 0.

# Unit 3: Regression-Based Methods

## 10. Logistic Regression

``` r
log_model_subset <- glm(Churn ~ Tenure + MonthlyCharges + TotalCharges, data = df_filtered, family = "binomial")

summary(log_model_subset)
```

    ## 
    ## Call:
    ## glm(formula = Churn ~ Tenure + MonthlyCharges + TotalCharges, 
    ##     family = "binomial", data = df_filtered)
    ## 
    ## Coefficients:
    ##                Estimate Std. Error z value Pr(>|z|)    
    ## (Intercept)    -0.98967    0.02259 -43.808   <2e-16 ***
    ## Tenure          0.05339    0.05913   0.903    0.367    
    ## MonthlyCharges  0.01628    0.04512   0.361    0.718    
    ## TotalCharges   -0.04872    0.07106  -0.686    0.493    
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## (Dispersion parameter for binomial family taken to be 1)
    ## 
    ##     Null deviance: 11602  on 9927  degrees of freedom
    ## Residual deviance: 11601  on 9924  degrees of freedom
    ## AIC: 11609
    ## 
    ## Number of Fisher Scoring iterations: 4

Looking first at the p-values, none of the predictors are good
predictors as their p-values are over 0.05. The coefficients show that
when the tenure and monthly charges increase so does the chances of a
customer churning, though not by much, meanwhile this does not hold true
for total charges which decreases the chances of a customer churning
when it increases. Due to the p-values shown though these coefficients
won’t be very useful as these variables are not good predictors for
customers churning rendering these coefficients irrelevant.

## 11. Regression in High Dimensions

The Primary challenges with high-dimensional regression are:

- Multicollinearity: Features become highly correlated with one another
  which destabilizes the model coefficients.

- Overfitting: With too many features, a model can easily memorize the
  training data noise instead of the actual signal.

- Computational Cost: More dimensions require exponentially more data
  and processing power to find meaningful patterns.

Potential Solutions:

- We can use dimensionality reduction techniques like Principal
  Component Analysis (PCA) to compress the data into fewer, uncorrelated
  variables, or we can use regularization methods (like Ridge and Lasso)
  to penalize and shrink the impact of less useful features.

``` r
pca_result <- prcomp(df_filtered %>% select(Tenure, MonthlyCharges, TotalCharges), 
                     center = TRUE, scale. = TRUE)

summary(pca_result)
```

    ## Importance of components:
    ##                           PC1    PC2     PC3
    ## Standard deviation     1.3798 1.0210 0.23197
    ## Proportion of Variance 0.6346 0.3475 0.01794
    ## Cumulative Proportion  0.6346 0.9821 1.00000

``` r
pca_result$rotation
```

    ##                       PC1        PC2        PC3
    ## Tenure         -0.5836690  0.5653370 -0.5828590
    ## MonthlyCharges -0.3847427 -0.8246693 -0.4146006
    ## TotalCharges   -0.7150550 -0.0177388  0.6988431

## 12. Ridge Regression

``` r
x <- model.matrix(Churn ~ ., data = df_filtered)[,-1]
y <- ifelse(df_filtered$Churn == "Yes", 1, 0)

set.seed(123)
cv_ridge <- cv.glmnet(x, y, alpha = 0, family = "binomial")

plot(cv_ridge, main = "Ridge Regression Penalization")
```

![](SA1_files/figure-gfm/33-1.png)<!-- -->

``` r
cat("Optimal Lambda for Ridge:", cv_ridge$lambda.min, "\n")
```

    ## Optimal Lambda for Ridge: 8.181858

## 13. Lasso Regression

``` r
set.seed(123)
cv_lasso <- cv.glmnet(x, y, alpha = 1, family = "binomial")

plot(cv_lasso, main = "Lasso Regression Penalization")
```

![](SA1_files/figure-gfm/34-1.png)<!-- -->

``` r
cat("Optimal Lambda for Lasso:", cv_lasso$lambda.min, "\n")
```

    ## Optimal Lambda for Lasso: 0.008181858

``` r
lasso_coefs <- coef(cv_lasso, s = "lambda.min")
print(lasso_coefs)
```

    ## 14 x 1 sparse Matrix of class "dgCMatrix"
    ##                             lambda.min
    ## (Intercept)                -0.97995773
    ## GenderMale                  .         
    ## SeniorCitizen1              .         
    ## PartnerYes                  .         
    ## DependentsYes               .         
    ## Tenure                      .         
    ## PhoneServiceYes             .         
    ## InternetServiceFiber optic  .         
    ## InternetServiceNo           .         
    ## ContractOne year           -0.04691165
    ## ContractTwo year            .         
    ## MonthlyCharges              .         
    ## TotalCharges                .         
    ## AvgChargePerMonth           .

The main advantage of Lasso Regression, especially compared to Ridge
Regression, is that it applies a penalty towards variables that aren’t
good predictors by forcing their coefficients to be 0. Allowing for a
simpler and easier to interpret model. As can be seen in the model given
by Lasso Regression, out of 13 predictors that was in the dataset 12 of
which were deemed insufficient to be predictors and were reduced to zero
as a result. This lines up with previous observations that predictors
such as Tenure and Monthly Charges are not good predictors. The only
predictor to survive is ContractOne year, retaining a -0.0469
coefficient. This means that when a customer has a contract that last
for one year it decreases the chances of a customer churning, though
only slightly. Otherwise though this dataset has no good predictors to
what may indicate as to why a customer may churn.
