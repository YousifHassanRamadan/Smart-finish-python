from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "artifacts" / "sample_room.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (768, 512), "#E8E2D8")
    draw = ImageDraw.Draw(image)
    # A simple hand-drawn room scene for a repeatable local smoke test.
    draw.polygon([(0, 350), (768, 350), (768, 512), (0, 512)], fill="#A98F70")
    draw.rectangle((70, 55, 325, 270), fill="#B8D4DB", outline="#FFFFFF", width=14)
    draw.line((197, 55, 197, 270), fill="#FFFFFF", width=9)
    draw.line((70, 160, 325, 160), fill="#FFFFFF", width=9)
    draw.rectangle((455, 115, 635, 330), fill="#B58F73", outline="#805F4D", width=6)
    draw.rectangle((105, 310, 440, 405), fill="#8A6A56")
    draw.rectangle((125, 280, 420, 360), fill="#D1B49A")
    draw.rectangle((92, 390, 145, 455), fill="#6E5547")
    draw.rectangle((402, 390, 455, 455), fill="#6E5547")
    draw.ellipse((500, 330, 595, 375), fill="#6E8060")
    draw.rectangle((542, 365, 552, 425), fill="#775E45")
    image.save(output, format="PNG")
    print(f"Created test room image: {output}")


if __name__ == "__main__":
    main()
