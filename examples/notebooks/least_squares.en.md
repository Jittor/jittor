# Fit a line with QR decomposition

Five measurements should follow a straight line. Two distinct input values normally suffice to determine a line, but the remaining measurements may not lie on it. Which line should you use? Fit a least-squares model, verify the solution and reuse the same factorization for a second set of readings.

This CPU lesson uses NumPy and Jittor with small matrices. Familiarity with [tensor shapes and matrix multiplication](basics.en.md) is helpful.

## Put the slope and intercept in one vector

Predict each reading as `slope × t + intercept`. Put `t` in the first column of the design matrix `A` and ones in the second. Each row represents one measurement. Stack the slope and intercept in a two-row column vector `w`. The five predictions are `A @ w`.

<!-- cell:1 -->

`A` has shape `(5, 2)` and the observation column `b` has shape `(5, 1)`. There are five equations for two parameters. Least squares minimizes the sum of squares of the entries of `A @ w - b`. Keeping a column axis on `b` makes adding further observations straightforward.

## Factor the design into orthonormal columns and a triangular matrix

The reduced QR decomposition gives `A = Q @ R`. The two columns of `Q` have unit length and are orthogonal, so `Q.T @ Q` is the two-by-two identity. `R` is a two-by-two upper triangular matrix. Check reconstruction and orthogonality separately.

<!-- cell:2 -->

Implementations can choose different signs. Flipping one column of `Q` and the corresponding row of `R` leaves the product unchanged. Comparing individual entries of the factors can reject a valid decomposition.

## Solve a two-by-two triangular system

Every possible prediction lies in the plane spanned by the two columns of `Q`. The coordinates of the observations projected onto this plane are `Q.T @ b`. No choice of parameters can fit the perpendicular component. It is therefore enough to solve `R @ w = Q.T @ b`.

<!-- cell:3 -->

`upper=True` selects the upper triangle. Expect slope two and intercept one, in agreement with NumPy’s independent least-squares solution. The triangular solver works directly without forming an inverse.

## Use residuals to check the fit

Define a residual as observation minus prediction. At a least-squares solution the residual should be nearly orthogonal to every design column. Otherwise moving the predictions along that column could reduce the squared error.

<!-- cell:4 -->

The five residuals are approximately `[0.2, -0.2, 0, -0.2, 0.2]`. Their mean square is `4 × 0.2² / 5 = 0.032`. A nonzero residual is compatible with an optimal fit.

## Fit two sensors on the same inputs

The second sensor uses the same sampling times but follows a different line. Only the number of observation columns changes. Reuse `Q` and `R` because `A` is unchanged. Each column of the result holds one sensor’s slope and intercept.

<!-- cell:5 -->

Rows of the prediction matrix correspond to two new times and columns to the sensors. At `t=0` the predictions `[1, -2]` equal the intercepts. Remember to include the column of ones for new inputs as well.

## When is the solution not unique?

If all measurements occur at `t=1`, the design columns are identical. The observations determine only the sum of the slope and intercept. Count how many independent directions are present by examining the singular values.

<!-- cell:6 -->

The original matrix has numerical rank two and the repeated-column matrix has rank one. This threshold reflects FP32 precision and matrix size. For real data, consider measurement noise as well. Check column independence before using the triangular solve. If the two columns coincide, collect observations at distinct inputs or change the model before interpreting the parameters separately.
