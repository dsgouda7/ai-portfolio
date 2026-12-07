"""Verify self-contained HTML embedding and pixel-preserving frame packaging."""

import base64
from copy import deepcopy
import hashlib
from html import unescape
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from lib.notebook_replays import (
    ERROR_FEEDBACK_FILE, FORWARD_STEP_FILES, NATIVE_PLAYER_MARKERS, NOTEBOOK_SIZE_LIMIT, REPLAY_FILES,
    _packed_html, embed_notebook_images,
    refresh_embedded_replays, saved_replay,
)


HERE = Path(__file__).resolve().parents[1]


class FrameParser(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag == "iframe":
            self.frame = dict(attrs)


class MediaParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []
        self.audio = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in ("img", "audio", "video", "source", "script", "link", "iframe"):
            for key in ("src", "href", "poster"):
                if values.get(key):
                    self.sources.append(values[key])
        if tag == "audio":
            self.audio.append(values["src"])


class NotebookReplayTests(unittest.TestCase):
    def fixture(self, directory):
        pixels = np.arange(8 * 9 * 4, dtype=np.uint16).reshape(8, 9, 4).astype(np.uint8)
        png = BytesIO()
        Image.fromarray(pixels).save(png, format="PNG")
        source = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        html = f'<img src="{source}"><button onclick="document.title=\'next\'">Next</button><script>var x=1;</script>'
        path = directory / REPLAY_FILES[0]
        path.write_bytes(html.encode())
        return pixels, path

    def test_full_html_and_scripts_are_embedded_in_an_isolated_frame(self):
        with TemporaryDirectory() as directory:
            pixels, path = self.fixture(Path(directory))
            result = saved_replay(path.name, images_directory=path.parent).data
        self.assertIn('sandbox="allow-scripts"', result)
        self.assertNotIn("allow-same-origin", result)
        parser = FrameParser()
        parser.feed(result)
        self.assertNotIn("src", parser.frame)
        document = unescape(re.search(r'srcdoc="([^"]+)"', result)[1])
        self.assertIn("<script>var x=1;</script>", document)
        self.assertIn("document.title='next'", document)
        self.assertNotIn("data:image/png", document)
        encoded = re.search(r"data:image/webp;base64,([^\"<]+)", document)[1]
        with Image.open(BytesIO(base64.b64decode(encoded))) as decoded:
            np.testing.assert_array_equal(np.asarray(decoded.convert("RGBA")), pixels)

    def test_missing_invalid_or_frame_free_replays_report_errors(self):
        with self.assertRaisesRegex(ValueError, "Unknown saved"):
            saved_replay("../private.html")
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                saved_replay(REPLAY_FILES[0], images_directory=Path(directory))
        with self.assertRaisesRegex(ValueError, "no embedded PNG"):
            _packed_html(b"<p>not a replay</p>")

    def test_tracker_refresh_preserves_empty_source_and_refuses_added_code(self):
        display = {
            "cell_type": "code", "source": [], "metadata": {"saved_replay": {"file": ERROR_FEEDBACK_FILE}},
            "outputs": [], "execution_count": None,
        }
        book = {"cells": [display]}
        refresh_embedded_replays(book)
        self.assertEqual(display["source"], [])
        self.assertEqual(len(display["outputs"]), 1)
        snapshot = deepcopy(book)
        refresh_embedded_replays(book)
        self.assertEqual(book, snapshot)
        display["source"] = ["print('keep my code')"]
        with self.assertRaisesRegex(ValueError, "display cell changed"):
            refresh_embedded_replays(book)
        with TemporaryDirectory() as directory:
            (Path(directory) / ERROR_FEEDBACK_FILE).write_text("<p>not the tracker</p>", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "interactive player"):
                saved_replay(ERROR_FEEDBACK_FILE, images_directory=Path(directory))

    def test_error_feedback_tracker_is_self_contained_and_code_free(self):
        result = saved_replay(ERROR_FEEDBACK_FILE).data
        document = unescape(re.search(r'srcdoc="([^"]+)"', result)[1])
        self.assertEqual(document.count('data-case-header='), 3)
        self.assertEqual(document.count('class="step"'), 6)
        self.assertEqual(document.count('data-case='), 18)
        self.assertIn('<table class="comparison">', document)
        self.assertIn('data-player="gradient-three-cases"', document)
        self.assertNotIn('type="range"', document)
        for element_id in ("play", "next", "reset", "status"):
            self.assertIn(f'id="{element_id}"', document)
        media = MediaParser()
        media.feed(document)
        self.assertEqual(media.sources, [])
        display = {
            "cell_type": "markdown", "source": [], "metadata": {"saved_replay": {"file": ERROR_FEEDBACK_FILE}},
        }
        refresh_embedded_replays({"cells": [display]})
        self.assertEqual(len(display["source"]), 1)
        self.assertNotIn("\n", display["source"][0])
        self.assertNotIn("outputs", display)
        self.assertIn('data-saved-replay=', display["source"][0])
        self.assertEqual(unescape(re.search(r'srcdoc="([^"]+)"', display["source"][0])[1]), document)

    def test_markdown_player_refresh_is_idempotent_and_preserves_user_edits(self):
        display = {
            "cell_type": "markdown", "source": [], "metadata": {"saved_replay": {"file": ERROR_FEEDBACK_FILE}},
        }
        book = {"cells": [display]}
        refresh_embedded_replays(book)
        snapshot = deepcopy(book)
        refresh_embedded_replays(book)
        self.assertEqual(book, snapshot)
        display["source"] = [display["source"][0] + "My edited caption"]
        with self.assertRaisesRegex(ValueError, "Markdown player changed"):
            refresh_embedded_replays(book)

    def test_cached_player_with_old_height_is_refreshed(self):
        display = {
            "cell_type": "code", "source": [], "metadata": {"saved_replay": {"file": ERROR_FEEDBACK_FILE}},
            "outputs": [], "execution_count": None,
        }
        book = {"cells": [display]}
        refresh_embedded_replays(book)
        snapshot = deepcopy(book)
        old_html = re.sub(r"height:\d+px", "height:600px", display["outputs"][0]["data"]["text/html"])
        self.assertNotEqual(old_html, snapshot["cells"][0]["outputs"][0]["data"]["text/html"])
        display["outputs"][0]["data"]["text/html"] = old_html
        display["metadata"]["saved_replay"]["output_sha256"] = hashlib.sha256(old_html.encode()).hexdigest()
        refresh_embedded_replays(book)
        self.assertEqual(book, snapshot)

    def test_lstm_cached_fixed_height_is_replaced_by_a_viewport_sized_embed(self):
        display = {
            "cell_type": "markdown", "source": [],
            "metadata": {"saved_replay": {"file": FORWARD_STEP_FILES[0]}},
        }
        book = {"cells": [display]}
        refresh_embedded_replays(book)
        snapshot = deepcopy(book)
        source = "".join(display["source"])
        old_html = re.sub(r"height:clamp\([^)]+\)", "height:1600px", source)
        self.assertNotEqual(source, old_html)
        display["source"] = [old_html]
        display["metadata"]["saved_replay"]["output_sha256"] = hashlib.sha256(old_html.encode()).hexdigest()
        refresh_embedded_replays(book)
        self.assertEqual(book, snapshot)

    def test_musical_frame_payload_and_clock_survive_lossless_packaging(self):
        with TemporaryDirectory() as directory:
            pixels, path = self.fixture(Path(directory))
            png = BytesIO()
            Image.fromarray(pixels).save(png, format="PNG")
            encoded = base64.b64encode(png.getvalue()).decode()
            payload = {"images": [encoded, encoded], "starts": [0, 0.55]}
            source = (path.read_text() + "<script>const data = " + json.dumps(payload)
                      + ';image.src="data:image/png;base64,"+data.images[1];</script>')
            packed = _packed_html(source.encode())
        start = packed.index('{"images":')
        decoded, _ = json.JSONDecoder().raw_decode(packed[start:])
        self.assertEqual(decoded["starts"], payload["starts"])
        self.assertIn('image.src="data:image/webp;base64,"', packed)
        for frame in decoded["images"]:
            with Image.open(BytesIO(base64.b64decode(frame))) as image:
                np.testing.assert_array_equal(np.asarray(image.convert("RGBA")), pixels)

    def test_refresh_updates_only_marked_display_outputs_and_keeps_sources(self):
        with TemporaryDirectory() as directory:
            _, path = self.fixture(Path(directory))
            experiment = {"cell_type": "code", "source": ["print('keep')"], "metadata": {},
                          "outputs": [{"output_type": "stream", "text": "keep"}], "execution_count": 8}
            display = {"cell_type": "code", "source": [f'saved_replay("{path.name}")'],
                       "metadata": {"saved_replay": {"file": path.name}}, "outputs": [], "execution_count": None}
            book = {"cells": [experiment, display]}
            original = deepcopy(experiment)
            refresh_embedded_replays(book, images_directory=path.parent)
            self.assertEqual(book["cells"][0], original)
            self.assertEqual(display["source"], [f'saved_replay("{path.name}")'])
            self.assertEqual(display["metadata"]["saved_replay"]["source_sha256"],
                             hashlib.sha256(path.read_bytes()).hexdigest())
            snapshot = deepcopy(book)
            refresh_embedded_replays(book, images_directory=path.parent)
            self.assertEqual(book, snapshot)
            display["outputs"][0]["data"]["text/html"] = ""
            refresh_embedded_replays(book, images_directory=path.parent)
            self.assertEqual(book, snapshot)

    def test_refresh_accepts_valid_html_stored_as_lines_without_replacing_the_output(self):
        with TemporaryDirectory() as directory:
            _, path = self.fixture(Path(directory))
            display = {
                "cell_type": "code", "source": [f'saved_replay("{path.name}")'],
                "metadata": {"saved_replay": {"file": path.name}},
                "outputs": [], "execution_count": None,
            }
            book = {"cells": [display]}
            refresh_embedded_replays(book, images_directory=path.parent)
            html = display["outputs"][0]["data"]["text/html"]
            display["outputs"][0]["data"]["text/html"] = html.splitlines(keepends=True)
            snapshot = deepcopy(book)
            refresh_embedded_replays(book, images_directory=path.parent)
            self.assertEqual(book, snapshot)

    def test_notebook_has_all_saved_players_with_persistent_html_outputs(self):
        books = [
            json.loads((HERE / name).read_text(encoding="utf-8"))
            for name in ("01A-sequence-memory-theory.ipynb", "01A1-sequence-memory-worked-details.ipynb")
        ]
        cells = [cell for book in books for cell in book["cells"]
                 if "saved_replay" in cell.get("metadata", {})]
        self.assertEqual({cell["metadata"]["saved_replay"]["file"] for cell in cells}, set(REPLAY_FILES))
        for book in books:
            local = [cell["metadata"]["saved_replay"]["file"] for cell in book["cells"]
                     if "saved_replay" in cell.get("metadata", {})]
            self.assertEqual(len(local), len(set(local)))
        for cell in cells:
            filename = cell["metadata"]["saved_replay"]["file"]
            if cell["cell_type"] == "markdown":
                self.assertNotIn("outputs", cell)
                self.assertNotIn("execution_count", cell)
                html = "".join(cell["source"])
            else:
                self.assertEqual("".join(cell["source"]), f'saved_replay("{filename}")')
                outputs = [output for output in cell["outputs"] if "text/html" in output.get("data", {})]
                self.assertEqual(len(outputs), 1)
                html = "".join(outputs[0]["data"]["text/html"])
            self.assertIn('srcdoc="', html)
            self.assertIn(f'data-saved-replay="{filename}"', html)
        self.assertLess((HERE / "01A1-sequence-memory-worked-details.ipynb").stat().st_size, NOTEBOOK_SIZE_LIMIT)
        self.assertLess((HERE / "01A-sequence-memory-theory.ipynb").stat().st_size, NOTEBOOK_SIZE_LIMIT)

    def test_existing_animation_can_use_markdown_without_a_display_code_cell(self):
        with TemporaryDirectory() as directory:
            _, path = self.fixture(Path(directory))
            cell = {"cell_type": "markdown", "source": [],
                    "metadata": {"saved_replay": {"file": path.name}}}
            book = {"cells": [cell]}
            refresh_embedded_replays(book, images_directory=path.parent)
            self.assertNotIn("outputs", cell)
            self.assertNotIn("execution_count", cell)
            self.assertIn(f'data-saved-replay="{path.name}"', "".join(cell["source"]))
            snapshot = deepcopy(book)
            refresh_embedded_replays(book, images_directory=path.parent)
            self.assertEqual(book, snapshot)

    def test_png_and_svg_links_become_persistent_attachments_without_network_paths(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            _, path = self.fixture(directory)
            pixels = np.zeros((4, 4, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(directory / "picture.png")
            svg = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0L1 1"/></svg>'
            (directory / "vector.svg").write_text(svg, encoding="utf-8")
            cell = {"cell_type": "markdown", "source": [
                "![Picture](images/picture.png)\n[Zoomable vector](images/vector.svg)\n",
            ]}
            book = {"cells": [cell]}
            embed_notebook_images(book, images_directory=directory)
            self.assertNotIn("images/", "".join(cell["source"]))
            self.assertIn("attachment:vector.svg", "".join(cell["source"]))
            self.assertEqual(cell["attachments"]["vector.svg"]["image/svg+xml"], svg)
            self.assertEqual(
                base64.b64decode(cell["attachments"]["picture.png"]["image/png"]),
                (directory / "picture.png").read_bytes(),
            )
            snapshot = deepcopy(book)
            embed_notebook_images(book, images_directory=directory)
            self.assertEqual(book, snapshot)

    def test_notebook_visuals_and_audio_have_no_separate_asset_dependencies(self):
        books = [
            json.loads((HERE / name).read_text(encoding="utf-8"))
            for name in ("01A-sequence-memory-theory.ipynb", "01A1-sequence-memory-worked-details.ipynb")
        ]
        book = {"cells": [cell for item in books for cell in item["cells"]]}
        players = {}
        for cell in book["cells"]:
            if cell["cell_type"] == "markdown":
                source = "".join(cell["source"])
                self.assertNotRegex(source, r"\]\(images/[^)]+\.(?:png|gif|svg|webp|wav|html)\)")
                for filename in re.findall(r"\]\(attachment:([^)]+)\)", source):
                    self.assertIn(filename, cell.get("attachments", {}))
                    bundle = cell["attachments"][filename]
                    if "image/svg+xml" in bundle:
                        vector = ElementTree.fromstring(bundle["image/svg+xml"])
                        for element in vector.iter():
                            for key, value in element.attrib.items():
                                if key.endswith("href"):
                                    self.assertTrue(value.startswith(("#", "data:")))
            marker = cell.get("metadata", {}).get("saved_replay")
            outputs = [
                item for item in cell.get("outputs", []) if "text/html" in item.get("data", {})
            ]
            if marker:
                self.assertEqual(len(outputs), 0 if cell["cell_type"] == "markdown" else 1)
            documents = ["".join(output["data"]["text/html"]) for output in outputs]
            if marker and cell["cell_type"] == "markdown":
                documents.append("".join(cell["source"]))
            for document in documents:
                frame = re.search(r'srcdoc="([^"]+)"', document)
                if frame:
                    document = unescape(frame[1])
                media = MediaParser()
                media.feed(document)
                self.assertTrue(all(value.startswith(("data:", "#")) for value in media.sources))
                if marker:
                    self.assertIsNotNone(frame)
                    players[marker["file"]] = media
        self.assertEqual(set(players), set(REPLAY_FILES))
        story = next(cell for cell in book["cells"] if cell["id"] == "968f14e7")
        original = story["attachments"]["01a-backprop-saved-cards.png"]["image/png"]
        self.assertEqual(
            base64.b64decode(original),
            (HERE / "images" / "01a-backprop-saved-cards.png").read_bytes(),
        )
        for kind in ("lstm", "gru"):
            media = players[f"01a-musical-{kind}-memory.html"]
            self.assertEqual(len(media.audio), 1)
            recording = base64.b64decode(media.audio[0].split(",", 1)[1], validate=True)
            self.assertEqual(recording, (HERE / "images" / f"01a-musical-{kind}-memory.wav").read_bytes())


if __name__ == "__main__":
    unittest.main()
