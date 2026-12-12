import re
import unicodedata


def normalitzar(text):
    text = text.lower().replace("’", "'")
    text = "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )
    return re.findall(r"\w+", text)


def calcular_wer(referencia, hipotesi):
    ref = normalitzar(referencia)
    hip = normalitzar(hipotesi)

    n = len(ref)
    m = len(hip)

    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i

    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hip[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    substitucions = 0
    omissions = 0
    insercions = 0

    i, j = n, m

    while i > 0 or j > 0:

        if (
            i > 0 and j > 0
            and ref[i - 1] == hip[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            i -= 1
            j -= 1

        elif (
            i > 0 and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            substitucions += 1
            i -= 1
            j -= 1

        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            omissions += 1
            i -= 1

        else:
            insercions += 1
            j -= 1

    errors = substitucions + omissions + insercions

    assert errors == dp[n][m]

    return {
        "paraules_referencia": n,
        "paraules_hipotesi": m,
        "substitucions": substitucions,
        "omissions": omissions,
        "insercions": insercions,
        "errors": errors,
        "wer_percent": 100 * errors / n if n else None
    }


def errors_paraules(referencia, hipotesi):
    resultat = calcular_wer(referencia, hipotesi)
    return resultat["errors"], resultat["paraules_referencia"]
