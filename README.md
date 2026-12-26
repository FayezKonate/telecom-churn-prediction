# \# Telecom Customer Churn Prediction

# 

# Predict which telecom customers are likely to leave.

# 

# \## Dataset

# \[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

# (Kaggle sample data): 7,043 customers, 26.5% churn.

# Put the CSV file in `data/`.

# 

# \## Key findings

# Churn rate by contract: month-to-month 42.7%, one year 11.3%, two year 2.8%.

# 

# \## Model

# Logistic regression. 80/20 stratified split, 5-fold cross-validation

# on the training set.

# 

# | Test set  | Default | Balanced |

# |-----------|---------|----------|

# | Recall    | 0.56    | 0.78     |

# | Precision | 0.66    | 0.50     |

# | Accuracy  | 0.81    | 0.74     |

# 

# I chose the balanced model, assuming that missing a churner costs more

# than a false alert.

# 

# \## Run

# &#x20;   pip install pandas scikit-learn

# &#x20;   python notebooks/01\_exploration.py

# &#x20;   python notebooks/02\_model.py

