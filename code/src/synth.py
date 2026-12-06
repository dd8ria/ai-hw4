"""Our own synthetic problem generators for all 29 skills. The generator computes the answer exactly
(with Fraction), so every answer is correct by construction. These problems are used ONLY as fine-tuning
data; any problem whose statement coincides with a test or val statement is dropped.
Problem texts are Ukrainian to match the task."""
import math
import random
from fractions import Fraction

from hw4common import format_fraction

R = random.Random(2026)


def ri(a, b):
    return R.randint(a, b)


def ch(xs):
    return R.choice(xs)


def dec(x, places=None):
    """Fraction -> '3,25' (Ukrainian decimal comma)."""
    s = format_fraction(Fraction(x), "1,1")
    return s.replace(".", ",")


def rdec(lo, hi, places):
    return Fraction(ri(lo * 10**places, hi * 10**places), 10**places)


SUP = {2: "²", 3: "³", 4: "⁴"}


# ------------------------------------------------------------- natural numbers
def n_add():
    a, b = ri(100, 9999), ri(100, 9999)
    return f"Обчисли: {a} + {b}", a + b


def n_sub():
    a = ri(200, 9999)
    b = ri(100, a - 1)
    return f"Обчисли: {a} - {b}", a - b


def n_mul():
    a, b = ch([(ri(12, 99), ri(11, 99)), (ri(100, 999), ri(2, 9)), (ri(1000, 9999), ri(2, 9))])
    return f"Обчисли: {a} × {b}", a * b


def n_div():
    d = ch([ri(2, 9), ri(11, 25)])
    q = ri(12, 9999)
    return f"Обчисли: {q * d} : {d}", q


def n_divrem():
    d = ri(3, 12)
    n = ri(d + 1, 500)
    if R.random() < 0.55:
        return f"Знайди неповну частку від ділення {n} на {d}.", n // d
    return f"Знайди остачу від ділення {n} на {d}.", n % d


def n_divtest():
    d = ch([2, 3, 5, 9, 10])
    nums = [ri(100, 999) for _ in range(8)]
    return f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?", sum(x % d == 0 for x in nums)


def n_gcd():
    g = ri(2, 15)
    a, b = g * ri(1, 9), g * ri(1, 9)
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", math.gcd(a, b)


def n_lcm():
    a, b = ri(4, 40), ri(4, 40)
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", math.lcm(a, b)


def n_order():
    b, c = ri(2, 20), ri(2, 9)
    if R.random() < 0.5:
        a = ri(10, 99)
        return f"Обчисли: {a} + {b} × {c}", a + b * c
    a = ri(b * c, b * c + 90)
    return f"Обчисли: {a} - {b} × {c}", a - b * c


def n_power():
    e = ch([2, 2, 3, 3, 4])
    base = ri(2, 15 if e == 2 else (9 if e == 3 else 5))
    k = ri(1, 30)
    v = base ** e
    form = ch(["plain", "plus", "minus"])
    if form == "plain":
        return f"Обчисли: {base}{SUP[e]}", v
    if form == "plus" or v <= k:
        return f"Обчисли: {base}{SUP[e]} + {k}", v + k
    return f"Обчисли: {base}{SUP[e]} - {k}", v - k


def n_round():
    name, p = ch([("десятків", 10), ("сотень", 100), ("тисяч", 1000)])
    n = ri(p + 1, 999999 if p > 10 else 99999)
    return f"Округли число {n} до {name}.", (n + p // 2) // p * p


# ------------------------------------------------------------- decimals and fractions
def d_add():
    a, b = rdec(1, 30, ch([1, 2])), rdec(1, 30, ch([1, 2]))
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


def d_sub():
    a = rdec(5, 40, 2)
    b = rdec(1, int(a) - 1, 1)
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


def d_mul10():
    p = ch([10, 100, 1000])
    a = ch([rdec(1, 999, ch([1, 2, 3])), Fraction(ri(10, 999))])
    s = str(a.numerator) if a.denominator == 1 else dec(a)
    if R.random() < 0.5:
        return f"Обчисли: {s} × {p}", a * p
    return f"Обчисли: {s} : {p}", a / p


def f_mixed():
    b = ri(2, 12)
    a = b * ri(1, 15) + ri(1, b - 1)
    if R.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {a}/{b}.", a // b
    return f"Запиши неправильний дріб {a}/{b} мішаним числом. Яка в нього дробова частина?", Fraction(a % b, b)


def f_reduce():
    k = ri(2, 20)
    x, y = ri(1, 12), ri(2, 15)
    while x >= y or math.gcd(x, y) != 1:
        x, y = ri(1, 12), ri(2, 15)
    a, b = x * k, y * k
    q = R.random()
    if q < 0.4:
        return f"Скороти дріб {a}/{b} повністю. Який чисельник має скорочений дріб?", x
    if q < 0.8:
        return f"Скороти дріб {a}/{b} повністю. Який знаменник має скорочений дріб?", y
    return f"На яке найбільше число можна скоротити дріб {a}/{b}?", math.gcd(a, b)


# ------------------------------------------------------------- equations
def eq_add_sub():
    x, a = ri(5, 900), ri(3, 500)
    f = ri(0, 3)
    if f == 0:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", x
    if f == 1:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", x
    if f == 2:
        x = a + ri(1, 900)
        return f"Розв'яжи рівняння: x - {a} = {x - a}", x
    return f"Розв'яжи рівняння: {x + a} - x = {a}", x


def eq_mul():
    x, a = ri(2, 60), ri(2, 12)
    f = ri(0, 3)
    if f == 0:
        return f"Розв'яжи рівняння: x × {a} = {x * a}", x
    if f == 1:
        return f"Розв'яжи рівняння: {a} × x = {x * a}", x
    if f == 2:
        return f"Розв'яжи рівняння: x : {a} = {x}", x * a
    return f"Розв'яжи рівняння: {x * a} : x = {a}", x


# ------------------------------------------------------------- geometry
UNITS = ["мм", "см", "дм", "м", "км"]


def g_area():
    s, u = ri(2, 40), ch(UNITS)
    if R.random() < 0.6:
        return f"Площа квадрата дорівнює {s * s} {u}². Знайди довжину сторони.", s
    a = ri(2, 30)
    return f"Довжина прямокутника {a} {u}, а ширина {s} {u}. Знайди його площу.", a * s


def g_perim():
    s, u = ri(2, 90), ch(UNITS)
    if R.random() < 0.6:
        return f"Периметр квадрата дорівнює {4 * s} {u}. Знайди довжину сторони.", s
    a = ri(2, 90)
    return f"Довжина прямокутника {a} {u}, а ширина {s} {u}. Знайди його периметр.", 2 * (a + s)


def g_vol():
    u = ch(["см", "дм", "м"])
    f = ri(0, 2)
    if f == 0:
        h, base = ri(2, 15), ri(4, 90)
        return (f"Об'єм прямокутного паралелепіпеда дорівнює {h * base} {u}³, площа його основи {base} {u}². "
                f"Знайди висоту."), h
    if f == 1:
        a = ri(2, 15)
        return f"Знайди об'єм куба з ребром {a} {u}.", a ** 3
    a, b, c = ri(2, 15), ri(2, 15), ri(2, 15)
    return (f"Коробка має форму прямокутного паралелепіпеда з довжиною {a} {u}, шириною {b} {u} "
            f"і висотою {c} {u}. Знайди її об'єм."), a * b * c


# ------------------------------------------------------------- motion
MOVERS = ["Автобус", "Вантажівка", "Поїзд", "Катер", "Велосипедист", "Мотоцикліст", "Теплохід"]


def motion():
    who = ch(MOVERS)
    v, t = ri(8, 90), ri(2, 9)
    f = ri(0, 3)
    if f == 0:
        return f"{who} рухається рівномірно й долає {v * t} км за {t} год. Знайди швидкість руху в км/год.", v
    if f == 1:
        return (f"{who} рухається зі сталою швидкістю {v} км/год. Весь шлях становить {v * t} км. "
                f"Скільки годин триває рух?"), t
    if f == 2:
        return f"{who} рухається зі швидкістю {v} км/год. Яку відстань у кілометрах він подолає за {t} год?", v * t
    v2 = ri(8, 90)
    return (f"З двох міст назустріч одне одному одночасно виїхали два автомобілі. Швидкість першого {v} км/год, "
            f"швидкість другого {v2} км/год. Вони зустрілися через {t} год. Яка відстань між містами в кілометрах?"), \
        (v + v2) * t


# ------------------------------------------------------------- percentages
def p_pct():
    p = ch([5, 10, 20, 25, 30, 40, 50, 60, 75])
    base = ri(2, 40) * (100 // math.gcd(p, 100))
    part = base * p // 100
    f = ri(0, 4)
    if f == 0:
        return f"Знайди {p}% від числа {base}.", part
    if f == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", base
    if f == 2:
        return f"Ціна куртки {base} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", part
    if f == 3:
        return f"Велосипедист проїхав {p}% шляху, і це {part} км. Яка довжина всього шляху в кілометрах?", base
    return f"У класі зібрали {base} кг макулатури, з них {p}% зібрали хлопці. Скільки кілограмів зібрали хлопці?", part


# ------------------------------------------------------------- units
LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1_000_000}
LEN_ACC = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
LEN_LOC = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах", "км": "кілометрах"}
MASS = {"г": 1, "кг": 1000, "ц": 100_000, "т": 1_000_000}
MASS_ACC = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
MASS_LOC = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах", "т": "тоннах"}
TIME = {"с": 1, "хв": 60, "год": 3600, "доба": 86400}
TIME_ACC = {"с": "секунди", "хв": "хвилини", "год": "години", "доба": "доби"}
TIME_LOC = {"с": "секундах", "хв": "хвилинах", "год": "годинах"}


def _convert(table, acc, loc, pairs_compound):
    if R.random() < 0.7:
        a, b = R.sample(list(acc), 2)
        if table[a] > table[b]:                       # to smaller units
            n = ri(2, 60)
        else:                                         # to larger units: usually pick a multiple
            n = ri(1, 60) * table[b] // table[a] if R.random() < 0.8 else ri(1, 99)
        return f"Переведи {n} {a} у {acc[b]}.", Fraction(n * table[a], table[b])
    big, small = ch(pairs_compound)
    x, y = ri(1, 40), ri(1, table[big] // table[small] - 1)
    return f"Запиши в {loc[small]}: {x} {big} {y} {small}.", Fraction(x * table[big] + y * table[small], table[small])


def u_len():
    return _convert(LEN, LEN_ACC, LEN_LOC, [("м", "см"), ("м", "дм"), ("дм", "см"), ("см", "мм"), ("км", "м")])


def u_mass():
    return _convert(MASS, MASS_ACC, MASS_LOC, [("кг", "г"), ("ц", "кг"), ("т", "ц"), ("т", "кг")])


def u_time():
    t = {k: v for k, v in TIME.items() if k != "доба"}
    return _convert(t, {k: TIME_ACC[k] for k in t}, TIME_LOC, [("год", "хв"), ("хв", "с")])


# ------------------------------------------------------------- averages
def avg():
    k = ri(3, 5)
    m = ri(10, 80)
    xs = [m + ri(-9, 9) for _ in range(k - 1)]
    xs.append(m * k - sum(xs))
    if min(xs) <= 0:
        xs = [m] * k
    if R.random() < 0.5:
        return f"Знайди середнє арифметичне чисел {', '.join(map(str, xs[:-1]))} і {xs[-1]}.", m
    return (f"Учень записував, скільки хвилин він читав щодня: {', '.join(f'{x} хв' for x in xs)}. "
            f"Знайди, скільки хвилин у середньому він читав за день."), m


# ------------------------------------------------------------- word problems
def word1():
    f = ri(0, 4)
    a, b = ri(100, 900), ri(100, 900)
    if f == 0:
        return f"У першому класі зібрали {a} кг яблук, а в другому {b} кг. Скільки кілограмів яблук зібрали разом?", a + b
    if f == 1:
        a, b = max(a, b), min(a, b)
        return f"Перша річка має довжину {a} км, а друга {b} км. На скільки кілометрів перша річка довша?", a - b
    if f == 2:
        p, k = ri(5, 99), ri(2, 12)
        return f"Одна книжка коштує {p} грн. Скільки гривень треба заплатити за {k} таких книжок?", p * k
    if f == 3:
        p, k = ri(5, 99), ri(2, 12)
        return f"За {k} однакових ручок заплатили {p * k} грн. Скільки гривень коштує одна ручка?", p
    a, b = max(a, b), min(a, b)
    return f"На складі було {a} мішків цукру. Продали {b} мішків. Скільки мішків залишилося?", a - b


def word2():
    f = ri(0, 3)
    if f == 0:
        a = ri(400, 999)
        b, c = ri(50, a // 2), ri(30, a // 3)
        return (f"У бочці було {a} л води. Для поливу взяли {b} л, а потім ще {c} л. "
                f"Скільки літрів води залишилося?"), a - b - c
    if f == 1:
        a, b = ri(200, 700), ri(50, 300)
        c = ri(50, a + b - 1)
        return (f"У бібліотеці було {a} книжок. Привезли ще {b} книжок, а потім видали читачам {c} книжок. "
                f"Скільки книжок стало в бібліотеці?"), a + b - c
    if f == 2:
        k, n, e = ri(3, 12), ri(4, 30), ri(1, 20)
        return (f"У залі {k} рядів, у кожному ряду {n} крісел, а ще {e} крісел стоять окремо. "
                f"Скільки всього крісел у залі?"), k * n + e
    k = ri(3, 9)
    total = k * ri(10, 90)
    a = ri(1, total - 1)
    return (f"Першого дня зібрали {a} кг огірків, а другого дня {total - a} кг. Усі огірки порівну розклали "
            f"у {k} ящиків. Скільки кілограмів огірків у кожному ящику?"), total // k


GENERATORS = {
    "N-ADD-MULTI": n_add, "N-SUB-MULTI": n_sub, "N-MUL-MULTI": n_mul, "N-DIV-MULTI": n_div,
    "N-DIVREM": n_divrem, "N-DIVTEST": n_divtest, "N-GCD": n_gcd, "N-LCM": n_lcm, "N-ORDER": n_order,
    "N-POWER": n_power, "N-ROUND": n_round, "D-ADD": d_add, "D-SUB": d_sub, "D-MUL10": d_mul10,
    "F-MIXED": f_mixed, "F-REDUCE": f_reduce, "EQ-ADD-SUB": eq_add_sub, "EQ-MUL": eq_mul,
    "G-AREA": g_area, "G-PERIM": g_perim, "G-VOL": g_vol, "MOTION": motion, "P-PCT": p_pct,
    "U-LEN": u_len, "U-MASS": u_mass, "U-TIME": u_time, "AVG": avg, "WORD-1": word1, "WORD-2": word2,
}


def make_synthetic(per_skill, exclude_statements=()):
    """Return a list of dict(id, skill, statement, answer) with canonical answers."""
    excl, seen, rows = set(exclude_statements), set(), []
    for skill, gen in GENERATORS.items():
        k, tries = 0, 0
        while k < per_skill and tries < per_skill * 50:
            tries += 1
            st, ans = gen()
            if st in excl or st in seen:
                continue
            seen.add(st)
            rows.append({"id": f"syn_{skill}_{k}", "skill": skill, "statement": st,
                         "answer": format_fraction(Fraction(ans), st)})
            k += 1
    return rows
