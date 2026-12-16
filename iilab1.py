
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

pd.set_option("display.precision", 2)



# Чтение данных

data = pd.read_csv('titanic_train.csv', index_col='PassengerId')

print("=" * 60)
print("Первые 5 строк")
print("=" * 60)
print(data.head(5))

print("\n" + "=" * 60)
print("Описательная статистика")
print("=" * 60)
print(data.describe())



print("\n" + "=" * 60)
print("Пассажиры из Cherbourg с Fare > 200")
print("=" * 60)
print(data[(data['Embarked'] == 'C') & (data.Fare > 200)].head())

print("\n" + "=" * 60)
print("Они же, отсортированные по Fare (убывание)")
print("=" * 60)
print(data[(data['Embarked'] == 'C') &
           (data['Fare'] > 200)].sort_values(by='Fare',
                                             ascending=False).head())


# Добавление нового признака Age_category

def age_category(age):
    '''
    < 30 -> 1
    >= 30, <55 -> 2
    >= 55 -> 3
    '''
    if age < 30:
        return 1
    elif age < 55:
        return 2
    else:
        return 3


# Способ 1: list comprehension
data['Age_category'] = [age_category(age) for age in data.Age]

# Способ 2: apply (эквивалент)
data['Age_category'] = data['Age'].apply(age_category)



# 1. Сколько мужчин / женщин было на борту?

print("\n" + "=" * 60)
print("1. Количество мужчин и женщин")
print("=" * 60)
print(data['Sex'].value_counts())



# 2. Распределение Pclass по полу. Сколько людей во 2 классе?

print("\n" + "=" * 60)
print("2. Распределение Pclass по полу")
print("=" * 60)
print(data.groupby(['Sex', 'Pclass']).size())

print("\nКросс-таблица Sex × Pclass:")
print(pd.crosstab(data['Sex'], data['Pclass']))

print("\nВсего во 2 классе:", (data['Pclass'] == 2).sum())
print("Мужчин во 2 классе:",
      ((data['Pclass'] == 2) & (data['Sex'] == 'male')).sum())
print("Женщин во 2 классе:",
      ((data['Pclass'] == 2) & (data['Sex'] == 'female')).sum())




# 3. Медиана и стандартное отклонение Fare

print("\n" + "=" * 60)
print("3. Медиана и std Fare")
print("=" * 60)
print(f"Медиана Fare: {data['Fare'].median():.2f}")
print(f"Стандартное отклонение Fare: {data['Fare'].std():.2f}")



# 4. Средний возраст выживших выше, чем у погибших?

print("\n" + "=" * 60)
print("4. Средний возраст по Survived")
print("=" * 60)
mean_age_by_survived = data.groupby('Survived')['Age'].mean()
print(mean_age_by_survived)
print(f"\nСредний возраст погибших (0): "
      f"{mean_age_by_survived[0]:.2f}")
print(f"Средний возраст выживших (1): "
      f"{mean_age_by_survived[1]:.2f}")


# 5. Доли выживших среди молодых (<30) и пожилых (>60)

print("\n" + "=" * 60)
print("5. Доля выживших среди молодых (<30) и пожилых (>60)")
print("=" * 60)
young = data[data['Age'] < 30]['Survived'].mean() * 100
old = data[data['Age'] > 60]['Survived'].mean() * 100
print(f"Молодые (<30): {young:.1f}%")
print(f"Пожилые (>60): {old:.1f}%")



# 6. Доли выживших среди мужчин и женщин

print("\n" + "=" * 60)
print("6. Доля выживших по полу")
print("=" * 60)
survival_by_sex = data.groupby('Sex')['Survived'].mean() * 100
print(survival_by_sex)
print(f"\nМужчины: {survival_by_sex['male']:.1f}%")
print(f"Женщины: {survival_by_sex['female']:.1f}%")


# 7. Самое популярное мужское имя

print("\n" + "=" * 60)
print("7. Топ мужских имён")
print("=" * 60)
male_names = data[data['Sex'] == 'male']['Name'].str.extract(
    r'\.\s+(\w+)')[0]
print(male_names.value_counts().head(10))


# 8. Средний возраст по полу и классу

print("\n" + "=" * 60)
print("8. Средний возраст Sex × Pclass")
print("=" * 60)
print(data.pivot_table(values='Age', index='Sex',
                       columns='Pclass', aggfunc='mean').round(2))

print("\nПроверка утверждений:")
print("1) Мужчины 1 класса старше 40? ",
      data[(data['Sex'] == 'male') &
           (data['Pclass'] == 1)]['Age'].mean() > 40)
print("2) Женщины 1 класса старше 40? ",
      data[(data['Sex'] == 'female') &
           (data['Pclass'] == 1)]['Age'].mean() > 40)

print("3) Мужчины старше женщин в каждом классе?")
for pclass in [1, 2, 3]:
    m = data[(data['Sex'] == 'male') &
             (data['Pclass'] == pclass)]['Age'].mean()
    f = data[(data['Sex'] == 'female') &
             (data['Pclass'] == pclass)]['Age'].mean()
    print(f"   Pclass={pclass}: мужчины={m:.1f}, женщины={f:.1f}, "
          f"мужчины старше: {m > f}")

print("4) Средний возраст по классам (1 > 2 > 3)?")
for pclass in [1, 2, 3]:
    print(f"   Pclass={pclass}: "
          f"{data[data['Pclass'] == pclass]['Age'].mean():.1f}")




print("\n" + "=" * 60)
print("Готово!")
print("=" * 60)