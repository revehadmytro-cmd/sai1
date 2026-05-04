import math
import random

# ==============================
# Лабораторна робота №1
# Варіант 27
# Штучні нейронні мережі
# ==============================

random.seed(27)


def step_function(s, threshold):
    """Порогова функція активації."""
    return 1 if s >= threshold else 0


def logical_and(x1, x2):
    s = x1 * 1 + x2 * 1
    return step_function(s, 1.5)


def logical_or(x1, x2):
    s = x1 * 1 + x2 * 1
    return step_function(s, 0.5)


def logical_not(x):
    s = x * (-1.5)
    return step_function(s, -1)


def logical_xor(x1, x2):
    # Перший прихований нейрон: x1 AND NOT x2
    s1 = x1 * 1 + x2 * (-1)
    y1 = step_function(s1, 0.5)

    # Другий прихований нейрон: NOT x1 AND x2
    s2 = x1 * (-1) + x2 * 1
    y2 = step_function(s2, 0.5)

    # Вихідний нейрон: y1 OR y2
    s3 = y1 * 1 + y2 * 1
    y = step_function(s3, 0.5)

    return y


def custom_truth_table_network(x1, x2, x3):
    # Мережа для таблиці істинності з індивідуального завдання:
    # 000 -> 1, 010 -> 1, 100 -> 0, 111 -> 1
    s = x1 * (-1) + x2 * 1 + x3 * 1 + 0.5
    return 1 if s >= 0 else 0


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


class SimpleTimeSeriesNetwork:
    def __init__(self, input_count=3, hidden_count=5, learning_rate=0.08):
        self.input_count = input_count
        self.hidden_count = hidden_count
        self.learning_rate = learning_rate
        self.w1 = [[random.uniform(-1, 1) for _ in range(input_count)] for _ in range(hidden_count)]
        self.b1 = [random.uniform(-1, 1) for _ in range(hidden_count)]
        self.w2 = [random.uniform(-1, 1) for _ in range(hidden_count)]
        self.b2 = random.uniform(-1, 1)

    def forward(self, x):
        hidden_sum = []
        hidden_out = []

        for j in range(self.hidden_count):
            s = self.b1[j]
            for i in range(self.input_count):
                s += x[i] * self.w1[j][i]
            hidden_sum.append(s)
            hidden_out.append(sigmoid(s))

        output = self.b2
        for j in range(self.hidden_count):
            output += hidden_out[j] * self.w2[j]

        return hidden_sum, hidden_out, output

    def train(self, x_train, y_train, epochs=20000, goal=0.00001):
        for epoch in range(1, epochs + 1):
            total_error = 0

            for x, target in zip(x_train, y_train):
                hidden_sum, hidden_out, output = self.forward(x)
                error = target - output
                total_error += error ** 2

                # Оновлення ваг вихідного шару
                for j in range(self.hidden_count):
                    self.w2[j] += self.learning_rate * error * hidden_out[j]
                self.b2 += self.learning_rate * error

                # Оновлення ваг прихованого шару
                for j in range(self.hidden_count):
                    hidden_error = error * self.w2[j] * hidden_out[j] * (1 - hidden_out[j])
                    for i in range(self.input_count):
                        self.w1[j][i] += self.learning_rate * hidden_error * x[i]
                    self.b1[j] += self.learning_rate * hidden_error

            mse = total_error / len(x_train)
            if mse < goal:
                return epoch, mse

        return epochs, mse

    def predict(self, x):
        return self.forward(x)[2]


def print_logic_tables():
    print("=== Моделювання логічних функцій ===")

    pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]

    print("\nAND")
    print("x1 x2 | y")
    for x1, x2 in pairs:
        print(f"{x1}  {x2}  | {logical_and(x1, x2)}")

    print("\nOR")
    print("x1 x2 | y")
    for x1, x2 in pairs:
        print(f"{x1}  {x2}  | {logical_or(x1, x2)}")

    print("\nNOT")
    print("x | y")
    for x in [0, 1]:
        print(f"{x} | {logical_not(x)}")

    print("\nXOR")
    print("x1 x2 | y")
    for x1, x2 in pairs:
        print(f"{x1}  {x2}  | {logical_xor(x1, x2)}")


def print_custom_truth_table():
    print("\n=== Індивідуальна таблиця істинності ===")
    rows = [
        (0, 0, 0, 1),
        (0, 1, 0, 1),
        (1, 0, 0, 0),
        (1, 1, 1, 1),
    ]
    print("x1 x2 x3 | очікувано | отримано")
    for x1, x2, x3, target in rows:
        result = custom_truth_table_network(x1, x2, x3)
        print(f"{x1}  {x2}  {x3}  |     {target}     |    {result}")


def time_series_forecast():
    print("\n=== Прогнозування часового ряду ===")
    data = [0.1, 4.8, 1.5, 4.4, 0.3, 5.4, 1.2, 5.2, 1.4, 5.9, 0.6, 5.4, 1.3, 4.2, 0.6]

    # Перші 13 значень використовуються для навчання, x14 та x15 - для тестування.
    train_data = data[:13]
    x_train = []
    y_train = []

    for i in range(len(train_data) - 3):
        x_train.append([train_data[i] / 10, train_data[i + 1] / 10, train_data[i + 2] / 10])
        y_train.append(train_data[i + 3] / 10)

    net = SimpleTimeSeriesNetwork(input_count=3, hidden_count=5, learning_rate=0.08)
    epochs, mse = net.train(x_train, y_train)

    print("Варіант: 27")
    print("Кількість епох:", epochs)
    print("MSE:", round(mse, 8))
    print("\nНавчальні дані:")
    print("вхідні значення -> очікувано -> прогноз")

    train_predictions = []
    for x, target in zip(x_train, y_train):
        pred = net.predict(x) * 10
        real = target * 10
        train_predictions.append(pred)
        print(f"{[round(v * 10, 2) for v in x]} -> {real:.2f} -> {pred:.2f}")

    test_input_14 = [data[10] / 10, data[11] / 10, data[12] / 10]
    test_input_15 = [data[11] / 10, data[12] / 10, data[13] / 10]

    pred_14 = net.predict(test_input_14) * 10
    pred_15 = net.predict(test_input_15) * 10

    print("\nТестування:")
    print(f"Прогноз x14 за x11, x12, x13: {pred_14:.2f}; реальне x14: {data[13]:.2f}")
    print(f"Прогноз x15 за x12, x13, x14: {pred_15:.2f}; реальне x15: {data[14]:.2f}")

    return data, train_predictions, pred_14, pred_15


if __name__ == "__main__":
    print_logic_tables()
    print_custom_truth_table()
    time_series_forecast()
