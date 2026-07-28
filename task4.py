from pulp import *

# Create Linear Programming Problem
problem = LpProblem("Profit_Maximization", LpMaximize)

# Decision Variables
A = LpVariable("Product_A", lowBound=0)
B = LpVariable("Product_B", lowBound=0)

# Objective Function
# Profit = 40*A + 30*B
problem += 40*A + 30*B

# Constraints
problem += 2*A + 1*B <= 100
problem += 1*A + 2*B <= 80

# Solve
problem.solve()

# Output
print("Status:", LpStatus[problem.status])
print("Product A =", A.varValue)
print("Product B =", B.varValue)
print("Maximum Profit = $", value(problem.objective))