import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from scipy.stats import pearsonr
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

FILE_PATH = "CS3-statedata.csv"
OUTPUT_DIR = "statistical_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(FILE_PATH)

required_columns = [
    "state",
    "population",
    "income",
    "illiteracy",
    "life_exp",
    "murder",
    "hs_grad",
    "frost",
    "area"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}\n"
        f"Available columns: {df.columns.tolist()}"
    )

analysis_df = df[
    ["state", "life_exp", "murder", "hs_grad", "income"]
].dropna().copy()

print("=" * 70)
print("Dataset Information")
print("=" * 70)
print(f"Number of observations: {len(analysis_df)}")
print(f"Columns: {df.columns.tolist()}")
print()

x_variable = "murder"
y_variable = "life_exp"

correlation, correlation_p_value = pearsonr(
    analysis_df[x_variable],
    analysis_df[y_variable]
)

alpha = 0.05

print("=" * 70)
print("Question 1: Pearson Correlation")
print("=" * 70)
print(f"Variables: {x_variable} and {y_variable}")
print(f"Pearson correlation coefficient: {correlation:.4f}")
print(f"P-value: {correlation_p_value:.12f}")

if correlation_p_value < alpha:
    print("The correlation is statistically significant at the 5% level.")
else:
    print("The correlation is not statistically significant at the 5% level.")

if correlation > 0:
    direction = "positive"
elif correlation < 0:
    direction = "negative"
else:
    direction = "no"

absolute_correlation = abs(correlation)

if absolute_correlation < 0.20:
    strength = "very weak"
elif absolute_correlation < 0.40:
    strength = "weak"
elif absolute_correlation < 0.60:
    strength = "moderate"
elif absolute_correlation < 0.80:
    strength = "strong"
else:
    strength = "very strong"

print(
    f"There is a {strength} {direction} linear relationship "
    f"between murder rate and life expectancy."
)

print(
    "States with higher murder rates tend to have lower life expectancy. "
    "This relationship may be associated with differences in public safety, "
    "poverty, healthcare access, inequality, and other social conditions. "
    "However, correlation does not prove causation."
)

simple_X = sm.add_constant(analysis_df[[x_variable]])

simple_model = sm.OLS(
    analysis_df[y_variable],
    simple_X
).fit()

analysis_df["simple_fitted"] = simple_model.fittedvalues
analysis_df["simple_residual"] = simple_model.resid

simple_influence = simple_model.get_influence()

analysis_df["simple_studentized_residual"] = (
    simple_influence.resid_studentized_internal
)

possible_scatter_outliers = analysis_df[
    analysis_df["simple_studentized_residual"].abs() > 2
].copy()

plt.figure(figsize=(10, 7))

plt.scatter(
    analysis_df[x_variable],
    analysis_df[y_variable],
    s=60,
    alpha=0.75
)

sorted_indices = np.argsort(
    analysis_df[x_variable].to_numpy()
)

plt.plot(
    analysis_df[x_variable].to_numpy()[sorted_indices],
    analysis_df["simple_fitted"].to_numpy()[sorted_indices],
    linewidth=2,
    label="Regression line"
)

for _, row in possible_scatter_outliers.iterrows():
    plt.annotate(
        row["state"],
        (row[x_variable], row[y_variable]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=9
    )

plt.xlabel("Murder Rate")
plt.ylabel("Life Expectancy")
plt.title("Scatter Plot of Murder Rate and Life Expectancy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

scatter_path = os.path.join(
    OUTPUT_DIR,
    "question2_murder_life_expectancy_scatter.png"
)

plt.savefig(scatter_path, dpi=300)
plt.show()

print()
print("=" * 70)
print("Question 2: Outlier Detection")
print("=" * 70)

if possible_scatter_outliers.empty:
    print(
        "No observations have an absolute studentized residual greater "
        "than 2. Therefore, there are no obvious outliers based on this rule."
    )
else:
    print(
        possible_scatter_outliers[
            [
                "state",
                "murder",
                "life_exp",
                "simple_studentized_residual"
            ]
        ].to_string(index=False)
    )

    print(
        "These states are relatively far from the general linear pattern. "
        "Possible reasons include unusual demographic, economic, regional, "
        "healthcare, or public-safety conditions."
    )

print(f"Scatter plot saved to: {scatter_path}")

dependent_variable = "life_exp"

independent_variables = [
    "murder",
    "hs_grad",
    "income"
]

X = sm.add_constant(
    analysis_df[independent_variables]
)

y = analysis_df[dependent_variable]

regression_model = sm.OLS(y, X).fit()

print()
print("=" * 70)
print("Question 3: Multiple Linear Regression")
print("=" * 70)
print(regression_model.summary())

coefficients = regression_model.params

equation = (
    f"Predicted life_exp = {coefficients['const']:.4f} "
    f"{coefficients['murder']:+.4f} × murder "
    f"{coefficients['hs_grad']:+.4f} × hs_grad "
    f"{coefficients['income']:+.6f} × income"
)

print()
print("Estimated regression model:")
print(equation)

print()
print("Coefficient interpretations:")

print(
    f"Intercept = {coefficients['const']:.4f}. "
    "This is the predicted life expectancy when murder rate, high-school "
    "graduation rate, and income are all zero. This value is mainly a "
    "mathematical reference because such conditions are unrealistic."
)

variable_descriptions = {
    "murder": "murder rate",
    "hs_grad": "high-school graduation rate",
    "income": "income"
}

for variable in independent_variables:
    coefficient = coefficients[variable]
    variable_p_value = regression_model.pvalues[variable]

    if coefficient >= 0:
        change = "increase"
    else:
        change = "decrease"

    print()
    print(
        f"{variable_descriptions[variable].title()} coefficient "
        f"= {coefficient:.6f}."
    )

    print(
        f"Holding the other variables constant, a one-unit increase in "
        f"{variable_descriptions[variable]} is associated with an estimated "
        f"{abs(coefficient):.6f}-year {change} in life expectancy."
    )

    if variable_p_value < alpha:
        print(
            f"This coefficient is statistically significant "
            f"(p = {variable_p_value:.6f})."
        )
    else:
        print(
            f"This coefficient is not statistically significant "
            f"(p = {variable_p_value:.6f})."
        )

r_squared = regression_model.rsquared
adjusted_r_squared = regression_model.rsquared_adj
overall_p_value = regression_model.f_pvalue
rmse = np.sqrt(
    np.mean(regression_model.resid ** 2)
)

print()
print("Model fit:")
print(f"R-squared: {r_squared:.4f}")
print(f"Adjusted R-squared: {adjusted_r_squared:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"Overall F-test p-value: {overall_p_value:.12f}")

print(
    f"The model explains approximately {r_squared * 100:.2f}% of the "
    "variation in life expectancy."
)

if overall_p_value < alpha:
    print(
        "The overall regression model is statistically significant. "
        "The three independent variables jointly provide useful information "
        "for explaining life expectancy."
    )
else:
    print(
        "The overall regression model is not statistically significant."
    )

if adjusted_r_squared >= 0.70:
    print("The model has relatively strong explanatory power.")
elif adjusted_r_squared >= 0.40:
    print(
        "The model has moderate explanatory power. It explains a meaningful "
        "portion of the variation, although other omitted variables may also "
        "affect life expectancy."
    )
else:
    print(
        "The model has relatively weak explanatory power. Additional "
        "variables or a different model may be needed."
    )

analysis_df["regression_fitted"] = regression_model.fittedvalues
analysis_df["regression_residual"] = regression_model.resid

print()
print("=" * 70)
print("Question 4: Residual Plots")
print("=" * 70)

for variable in independent_variables:
    plt.figure(figsize=(9, 6))

    plt.scatter(
        analysis_df[variable],
        analysis_df["regression_residual"],
        s=60,
        alpha=0.75
    )

    plt.axhline(
        y=0,
        linestyle="--",
        linewidth=1.5
    )

    plt.xlabel(variable_descriptions[variable].title())
    plt.ylabel("Residual")
    plt.title(
        f"Residuals versus "
        f"{variable_descriptions[variable].title()}"
    )
    plt.grid(alpha=0.3)
    plt.tight_layout()

    residual_plot_path = os.path.join(
        OUTPUT_DIR,
        f"question4_residuals_vs_{variable}.png"
    )

    plt.savefig(
        residual_plot_path,
        dpi=300
    )

    plt.show()

    print(f"Saved: {residual_plot_path}")

bp_statistic, bp_p_value, bp_f_statistic, bp_f_p_value = (
    het_breuschpagan(
        regression_model.resid,
        regression_model.model.exog
    )
)

dw_statistic = durbin_watson(
    regression_model.resid
)

print()
print("Regression diagnostics:")
print(f"Breusch-Pagan statistic: {bp_statistic:.4f}")
print(f"Breusch-Pagan p-value: {bp_p_value:.6f}")
print(f"Durbin-Watson statistic: {dw_statistic:.4f}")

print()
print("Assumption interpretation:")

print(
    "Linearity is reasonably satisfied when the residuals are randomly "
    "distributed around zero without a curved or systematic pattern."
)

if bp_p_value < alpha:
    print(
        "The Breusch-Pagan test is statistically significant, suggesting "
        "that the residual variance may not be constant."
    )
else:
    print(
        "The Breusch-Pagan test is not statistically significant. There is "
        "insufficient evidence that the residual variance is non-constant."
    )

if 1.5 <= dw_statistic <= 2.5:
    print(
        "The Durbin-Watson statistic is reasonably close to 2, suggesting "
        "that there is no strong residual autocorrelation."
    )
else:
    print(
        "The Durbin-Watson statistic may suggest some residual dependence. "
        "However, this statistic should be interpreted carefully because "
        "the dataset is cross-sectional rather than time-series data."
    )

print(
    "Observations far above or below zero may represent unusual states. "
    "Such observations may result from distinctive demographic, geographic, "
    "economic, healthcare, or social conditions."
)

influence = regression_model.get_influence()

analysis_df["studentized_residual"] = (
    influence.resid_studentized_external
)

analysis_df["cooks_distance"] = (
    influence.cooks_distance[0]
)

cooks_threshold = 4 / len(analysis_df)

influential_observations = analysis_df[
    (analysis_df["studentized_residual"].abs() > 2)
    | (analysis_df["cooks_distance"] > cooks_threshold)
].copy()

print()
print("Potentially unusual or influential observations:")

if influential_observations.empty:
    print(
        "No observations exceed the selected studentized-residual or "
        "Cook's-distance thresholds."
    )
else:
    print(
        influential_observations[
            [
                "state",
                "life_exp",
                "murder",
                "hs_grad",
                "income",
                "studentized_residual",
                "cooks_distance"
            ]
        ].sort_values(
            "cooks_distance",
            ascending=False
        ).to_string(index=False)
    )

print(
    f"Cook's-distance threshold: {cooks_threshold:.4f}"
)

print()
print("Analysis completed successfully.")
