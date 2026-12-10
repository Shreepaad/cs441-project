import requests
from bs4 import BeautifulSoup


def decode_google_doc(url: str) -> None:
    response = requests.get(url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    entries = []

    # Read rows from the document table
    for row in soup.find_all("tr"):
        cells = [cell.get_text(strip=True) for cell in row.find_all(["td", "th"])]

        if len(cells) != 3:
            continue

        try:
            x = int(cells[0])
            char = cells[1]
            y = int(cells[2])
            entries.append((char, x, y))
        except ValueError:
            # Skip header row
            continue

    if not entries:
        print("No coordinate data found.")
        return

    max_x = max(x for _, x, _ in entries)
    max_y = max(y for _, _, y in entries)

    grid = [[" " for _ in range(max_x + 1)]
            for _ in range(max_y + 1)]

    # Flip y-axis so message prints correctly
    for char, x, y in entries:
        grid[max_y - y][x] = char

    for row in grid:
        print("".join(row))


if __name__ == "__main__":
    decode_google_doc(
        "https://docs.google.com/document/d/e/2PACX-1vSvM5gDlNvt7npYHhp_XfsJvuntUhq184By5xO_pA4b_gCWeXb6dM6ZxwN8rE6S4ghUsCj2VKR21oEP/pub" )