# تسليم الموديل لـ Prediction API

## الموجود في الفولدر
| الملف | الاستخدام |
|---|---|
| `exported_model/` | الموديل (فيه الـ preprocessing جواه) + `threshold.txt` + `versions.txt` |
| `features.py` | **لازم يكون جنب كود الـ API**، وإلا الموديل مش هيتحمّل |
| `requirements.txt` | المكتبات بنفس النسخ اللي اتدرّب بيها الموديل (متثبّتة، فما تغيّرهاش) |
| `predict_example.py` | مثال شغال للتحميل والتوقع |
| `sample_input.json` | مثال input |

## التحميل
```python
import features                      # مهم
import mlflow.sklearn
model = mlflow.sklearn.load_model("exported_model")
threshold = float(open("exported_model/threshold.txt").read())   # 0.47
```

## الـ Input: صف واحد خام بـ 11 عمود
| العمود | النوع | القيم |
|---|---|---|
| `person_age` | رقم | 18 – 100 |
| `person_income` | رقم | > 0 |
| `person_home_ownership` | نص | RENT, OWN, MORTGAGE, OTHER |
| `person_emp_length` | رقم | >= 0 (ممكن يكون ناقص) |
| `loan_intent` | نص | EDUCATION, MEDICAL, VENTURE, PERSONAL, DEBTCONSOLIDATION, HOMEIMPROVEMENT |
| `loan_grade` | نص | **A, B, C, D, E, F, G فقط** |
| `loan_amnt` | رقم | > 0 |
| `loan_int_rate` | رقم | ممكن يكون ناقص |
| `loan_percent_income` | رقم | بين 0 و 1 |
| `cb_person_default_on_file` | نص | Y أو N |
| `cb_person_cred_hist_length` | رقم | >= 0 |

- أسماء الأعمدة لازم تطابق بالظبط (حروف صغيرة و underscores).
- `loan_grade` لو جت قيمة برا A–G الموديل هيدّي error، فاعمل لها validation (مثلاً Literal في Pydantic) وارجع 422.
- الـ preprocessing (تنضيف القيم الغلط وتعبية الناقص والـ scaling والـ encoding) كله جوه الموديل، فابعتله الصف الخام.

## الـ Output
- `default_probability = model.predict_proba(df)[:, 1][0]`
- `decision = 1 لو probability >= 0.47`، غير كده 0.
- ارجع الاتنين (الاحتمالية والقرار) في الـ response.

## تشغيل المثال
يفضّل Python 3.11 أو أحدث (الموديل اتدرّب على 3.13).
```
pip install -r requirements.txt
python predict_example.py
```

## معلومات عن الموديل
Gradient Boosting، اتدرّب على credit_risk_dataset، والـ threshold 0.47 متظبط عشان precision >= 0.80 بأعلى recall ممكن.
