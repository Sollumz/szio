"""Manages reading/writing Codewalker XML files"""

import logging
from abc import ABC as AbstractClass
from abc import abstractclassmethod, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Optional
from xml.etree import ElementTree as ET

from numpy import float32

from ..jenkhash import hash_string_literal, name_to_hash_literal
from ..types import Matrix, Quaternion, Vector


def get_xml_root_tag(source: Path | IO[bytes]) -> Optional[str]:
    """Gets the tag name of the root element without parsing the whole XML.

    `source` is a path or an open binary stream. Callers are responsible for
    existence checks (a missing path raises rather than returning None).
    """
    for event, elem in ET.iterparse(source, events=("start",)):
        return elem.tag
    return None


def indent(elem: ET.Element, level=0):
    """Custom indentation to get elements like <VerticesProperty /> to output nicely"""
    amount = "  "
    i = "\n" + level * amount
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + amount
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
        for elem in elem:
            indent(elem, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i

        # Indent innertext of elements on new lines. Used in cases like <VerticesProperty />
        if elem.text and len(elem.text.strip()) > 0 and elem.text.find("\n") != -1:
            lines = elem.text.strip().split("\n")
            for index, line in enumerate(lines):
                lines[index] = ((level + 1) * amount) + line
            elem.text = "\n" + "\n".join(lines) + i


def get_str_type(value: str):
    """Determine if a string is a bool, int, or float"""
    if isinstance(value, str):
        value_lower = value.lower()
        if value_lower == "true":
            return True
        elif value_lower == "false":
            return False

        try:
            return int(value)
        except:
            pass
        try:
            return float(value)
        except:
            pass

    return value


def format_value(value) -> str:
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(float32(value))
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def join_rows(values: list[str], per_line: int) -> str:
    """Join values `per_line` to a row, one row per line, with the text starting and ending on a new line."""
    rows = (values[i : i + per_line] for i in range(0, len(values), per_line))
    return "\n" + "\n".join(" ".join(row) for row in rows) + "\n"


class Element(AbstractClass):
    """Abstract XML element to base all other XML elements off of"""

    @property
    @abstractmethod
    def tag_name(self):
        raise NotImplementedError

    @classmethod
    def read_value_error(cls, element):
        raise ValueError(f"Invalid XML element '<{element.tag} />' for type '{cls.__name__}'!")

    @abstractclassmethod
    def from_xml(cls, element: ET.Element):
        """Convert ET.Element object to Element"""
        raise NotImplementedError

    @abstractmethod
    def to_xml(self):
        """Convert object to ET.Element object"""
        raise NotImplementedError

    @classmethod
    def from_xml_file(cls, filepath: Path | IO[bytes]):
        """Read XML from a path or an open binary stream"""
        element_tree = ET.ElementTree()
        element_tree.parse(filepath)
        return cls.from_xml(element_tree.getroot())

    def write_xml(self, filepath):
        """Write object as XML to filepath"""
        element = self.to_xml()
        indent(element)
        elementTree = ET.ElementTree(element)
        elementTree.write(filepath, encoding="UTF-8", xml_declaration=True)


class ElementTree(Element):
    """XML element that contains children defined by it's properties"""

    @classmethod
    def from_xml(cls: Element, element: ET.Element):
        """Convert ET.Element object to ElementTree"""
        new = cls()
        if new.tag_name != element.tag:
            new.tag_name = element.tag

        children_by_tag = {}
        for child in element:
            if child.tag not in children_by_tag:
                children_by_tag[child.tag] = child

        for prop_name, obj_element in vars(new).items():
            if isinstance(obj_element, Element):
                child = children_by_tag.get(obj_element.tag_name)
                if child is not None and obj_element.tag_name == child.tag:
                    # Add element to object if tag is defined in class definition
                    setattr(new, prop_name, type(obj_element).from_xml(child))
                elif isinstance(obj_element, ElementTree):
                    # ElementTree children (complex sub-structures) are set to None when
                    # missing, so callers can check existence with `if obj.child:`.
                    # ElementProperty children (leaf values) keep their defaults.
                    setattr(new, prop_name, None)
            elif isinstance(obj_element, AttributeProperty):
                # Add attribute to element if attribute is defined in class definition
                if obj_element.name in element.attrib:
                    obj_element.value = element.get(obj_element.name)

        return new

    def to_xml(self):
        """Convert ElementTree to ET.Element object"""
        root = ET.Element(self.tag_name)
        for child in vars(self).values():
            if isinstance(child, Element):
                element = child.to_xml()
                if element is not None:
                    root.append(element)
            elif isinstance(child, AttributeProperty):
                value = child.value
                if value is not None:
                    root.set(child.name, str(value))

        return root

    def __getattribute__(self, key: str, onlyValue: bool = True):
        try:
            obj = _object_getattribute(self, key)
        except AttributeError:
            # Key doesn't exist, return None
            return None
        if onlyValue and isinstance(obj, _PROPERTY_TYPES):
            return obj.value
        return obj

    def __setattr__(self, name: str, value) -> None:
        # Get the full object
        obj = self.__getattribute__(name, False)
        if (
            obj is not None
            and isinstance(obj, _PROPERTY_TYPES)
            and not isinstance(value, _PROPERTY_TYPES)
        ):
            # If the object is an ElementProperty or AttributeProperty, set it's value
            obj.value = value
            super().__setattr__(name, obj)
        else:
            super().__setattr__(name, value)

    def get_element(self, key):
        obj = self.__getattribute__(key, False)

        if isinstance(obj, ElementProperty):
            return obj


class MetaElementTree(ElementTree):
    """ElementTree whose children are matched by name hash rather than literal tag."""

    @classmethod
    def from_xml(cls, element: ET.Element):
        new = cls()

        children_by_hash = {}
        for child in element:
            key = name_to_hash_literal(child.tag)
            if key not in children_by_hash:
                children_by_hash[key] = child

        for prop_name, obj_element in vars(new).items():
            if isinstance(obj_element, Element):
                child = children_by_hash.get(name_to_hash_literal(obj_element.tag_name))
                if child is not None:
                    parsed = type(obj_element).from_xml(child)
                    parsed.tag_name = obj_element.tag_name
                    setattr(new, prop_name, parsed)
                elif isinstance(obj_element, ElementTree):
                    setattr(new, prop_name, None)
            elif isinstance(obj_element, AttributeProperty):
                if obj_element.name in element.attrib:
                    obj_element.value = element.get(obj_element.name)

        return new


@dataclass
class AttributeProperty:
    name: str
    _value: Any = None

    @property
    def value(self):
        return get_str_type(self._value)

    @value.setter
    def value(self, value):
        self._value = value


class ElementProperty(Element, AbstractClass):
    @property
    @abstractmethod
    def value_types(self):
        raise NotImplementedError

    tag_name = None

    def __init__(self, tag_name, value):
        super().__init__()
        self.tag_name = tag_name
        if value is not None and not isinstance(value, self.value_types):
            raise TypeError(f"Value of {type(self).__name__} must be one of {self.value_types}, not {type(value)}!")
        self.value = value


_PROPERTY_TYPES = (ElementProperty, AttributeProperty)
_object_getattribute = object.__getattribute__


class ListProperty(ElementProperty, AbstractClass):
    """Holds a list value. List can only contain values of one type."""

    item_tag_name = None
    allow_none_items = False  # Allow `None` in the list, remember to implement `create_element_for_none_item`
    value_types = list

    @property
    @abstractmethod
    def list_type(self) -> Element:
        raise NotImplementedError

    @property
    @abstractmethod
    def tag_name(self) -> Element:
        raise NotImplementedError

    def __init__(self, tag_name=None, value=None):
        super().__init__(tag_name or type(self).tag_name, value or [])

    @classmethod
    def from_xml(cls, element: ET.Element):
        new = cls(element.tag)

        children = element.findall(new.item_tag_name or new.list_type.tag_name)

        for child in children:
            new.value.append(new.list_type.from_xml(child))
        return new

    def to_xml(self):
        if self.value:
            return self._do_to_xml()

        return None

    def _do_to_xml(self):
        element = ET.Element(self.tag_name)

        for child in vars(self).values():
            if isinstance(child, AttributeProperty):
                element.set(child.name, str(child.value))

        if self.value:
            for item in self.value:
                if item is None:
                    if self.allow_none_items:
                        element.append(self.create_element_for_none_item())
                    else:
                        raise TypeError(f"{type(self).__name__} does not allow 'None' entries")
                    continue

                if self.item_tag_name:
                    item.tag_name = self.item_tag_name
                if isinstance(item, self.list_type):
                    element.append(item.to_xml())
                else:
                    raise TypeError(
                        f"{type(self).__name__} can only hold objects of type '{self.list_type.__name__}', not '{type(item)}'"
                    )

        return element

    def create_element_for_none_item(self) -> ET.Element:
        """Create an element to insert for 'None' entries when converting to XML."""
        raise NotImplementedError


class ListPropertyRequired(ListProperty):
    """Same as ListProperty but returns an empty element rather then None in case the passed element's value is empty or None"""

    def __init__(self, tag_name=None, value=None):
        super().__init__(tag_name or type(self).tag_name, value or [])

    def to_xml(self):
        return self._do_to_xml()


class TextProperty(ElementProperty):
    value_types = str

    def __init__(self, tag_name: str = "Name", value=None):
        super().__init__(tag_name, value or "")

    @staticmethod
    def from_xml(element: ET.Element):
        return TextProperty(element.tag, element.text)

    def to_xml(self):
        if not self.value or len(self.value) < 1:
            return None

        result = ET.Element(self.tag_name)
        result.text = self.value
        return result


class TextPropertyRequired(ElementProperty):
    """Same as TextProperty but returns an empty element rather then None in case the passed element's value is empty or None"""

    value_types = str

    def __init__(self, tag_name: str = "Name", value=None):
        super().__init__(tag_name, value or "")

    @staticmethod
    def from_xml(element: ET.Element):
        return TextPropertyRequired(element.tag, element.text)

    def to_xml(self):
        result = ET.Element(self.tag_name)
        if self.value or len(self.value) != 0:
            result.text = self.value

        return result


class ColorProperty(ElementProperty):
    value_types = list

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or [0, 0, 0])

    @staticmethod
    def from_xml(element: ET.Element):
        return ColorProperty(
            element.tag,
            [
                float(element.get("r", default=0)),
                float(element.get("g", default=0)),
                float(element.get("b", default=0)),
            ],
        )

    def to_xml(self):
        r = str(int(self.value[0]))
        g = str(int(self.value[1]))
        b = str(int(self.value[2]))
        return ET.Element(self.tag_name, attrib={"r": r, "g": g, "b": b})


class Vector2Property(ElementProperty):
    value_types = Vector

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or Vector((0, 0)))

    @staticmethod
    def from_xml(element: ET.Element):
        if not all(x in element.attrib.keys() for x in ["x", "y"]):
            return Vector2Property.read_value_error(element)

        return Vector2Property(
            element.tag, Vector((float(element.get("x", default=0)), float(element.get("y", default=0))))
        )

    def to_xml(self):
        x = str(float32(self.value.x))
        y = str(float32(self.value.y))
        return ET.Element(self.tag_name, attrib={"x": x, "y": y})


class VectorProperty(ElementProperty):
    value_types = Vector

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or Vector((0, 0, 0)))

    @staticmethod
    def from_xml(element: ET.Element):
        return VectorProperty(
            element.tag,
            Vector(
                (
                    float(element.get("x", default=0)),
                    float(element.get("y", default=0)),
                    float(element.get("z", default=0)),
                )
            ),
        )

    def to_xml(self):
        x = str(float32(self.value.x))
        y = str(float32(self.value.y))
        z = str(float32(self.value.z))
        return ET.Element(self.tag_name, attrib={"x": x, "y": y, "z": z})


class Vector4Property(ElementProperty):
    value_types = Vector

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or Vector((0, 0, 0, 0)))

    @staticmethod
    def from_xml(element: ET.Element):
        return Vector4Property(
            element.tag,
            Vector(
                (
                    float(element.get("x", default=0)),
                    float(element.get("y", default=0)),
                    float(element.get("z", default=0)),
                    float(element.get("w", default=0)),
                )
            ),
        )

    def to_xml(self):
        x = str(float32(self.value.x))
        y = str(float32(self.value.y))
        z = str(float32(self.value.z))
        w = str(float32(self.value[3])) if len(self.value) > 3 else "0"
        return ET.Element(self.tag_name, attrib={"x": x, "y": y, "z": z, "w": w})


class QuaternionProperty(ElementProperty):
    value_types = Quaternion

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or Quaternion())

    @staticmethod
    def from_xml(element: ET.Element):
        if not all(x in element.attrib.keys() for x in ["x", "y", "z", "w"]):
            QuaternionProperty.read_value_error(element)

        return QuaternionProperty(
            element.tag,
            Quaternion(
                (float(element.get("w")), float(element.get("x")), float(element.get("y")), float(element.get("z")))
            ),
        )

    def to_xml(self):
        x = str(float32(self.value.x))
        y = str(float32(self.value.y))
        z = str(float32(self.value.z))
        w = str(float32(self.value.w))
        return ET.Element(self.tag_name, attrib={"x": x, "y": y, "z": z, "w": w})


class MatrixProperty(ElementProperty):
    value_types = Matrix

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or Matrix())

    @staticmethod
    def from_xml(element: ET.Element):
        # One matrix row per line. Split each line on any whitespace (spaces,
        # tabs, or a mix) so files that delimit values with tabs parse correctly.
        # Rows may have fewer values than the matrix has columns (e.g. 4x3
        # fragment bound matrices); the remaining columns keep their defaults.
        rows = [line.split() for line in (element.text or "").splitlines()]
        rows = [row for row in rows if row]  # remove empty lines
        m = Matrix()
        for r_idx, row in enumerate(rows):
            for v_idx, value in enumerate(row):
                m[r_idx][v_idx] = float(value)
        return MatrixProperty(element.tag, m)

    def to_xml(self):
        if self.value is None:
            return

        matrix: Matrix = self.value

        lines = [" ".join([str(x) for x in row]) for row in matrix]

        element = ET.Element(self.tag_name)
        element.text = "\n".join(lines)

        return element


class Matrix33Property(ElementProperty):
    value_types = Matrix

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or Matrix(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))))

    @staticmethod
    def from_xml(element: ET.Element):
        # One matrix row per line. Split each line on any whitespace (spaces,
        # tabs, or a mix) so files that delimit values with tabs parse correctly.
        rows = [line.split() for line in (element.text or "").splitlines()]
        rows = [row for row in rows if row]  # remove empty lines
        m = Matrix(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        for r_idx, row in enumerate(rows):
            for v_idx, value in enumerate(row):
                m[r_idx][v_idx] = float(value)
        return Matrix33Property(element.tag, m)

    def to_xml(self):
        if self.value is None:
            return

        matrix: Matrix = self.value

        lines = [" ".join([str(x) for x in row]) for row in matrix]

        element = ET.Element(self.tag_name)
        element.text = "\n".join(lines)

        return element


class FlagsProperty(ElementProperty):
    value_types = list

    def __init__(self, tag_name: str = "Flags", value=None):
        super().__init__(tag_name, value or [])

    @staticmethod
    def from_xml(element: ET.Element):
        new = FlagsProperty(element.tag, [])
        if element.text and len(element.text.strip()) > 0:
            text = element.text.replace(" ", "").split(",")
            if not len(text) > 0:
                return FlagsProperty.read_value_error(element)

            for flag in text:
                new.value.append(flag)

        return new

    def to_xml(self):
        if len(self.value) < 1:
            return None

        element = ET.Element(self.tag_name)
        for item in self.value:
            # Should be a list of strings
            if not isinstance(item, str):
                raise TypeError("FlagsProperty can only contain str objects!")

        if len(self.value) > 0:
            element.text = ", ".join(self.value)
        return element


class ValueProperty(ElementProperty):
    value_types = (int, str, bool, float)

    def __init__(self, tag_name: str, value=0):
        super().__init__(tag_name, value)

    @staticmethod
    def from_xml(element: ET.Element):
        if not "value" in element.attrib:
            ElementProperty.read_value_error(element)

        return ValueProperty(element.tag, get_str_type(element.get("value")))

    def to_xml(self):
        value = self.value
        if isinstance(value, float):
            value = int(self.value) if self.value.is_integer() else float32(self.value)
        elif isinstance(value, bool):
            # CW expects lowercase bools in PSO/meta XMLs
            value = str(value).lower()
        return ET.Element(self.tag_name, attrib={"value": str(value)})


class StringValueProperty(ElementProperty):
    value_types = str

    def __init__(self, tag_name: str, value=""):
        super().__init__(tag_name, value)

    @staticmethod
    def from_xml(element: ET.Element):
        if not "value" in element.attrib:
            ElementProperty.read_value_error(element)

        return StringValueProperty(element.tag, element.get("value"))

    def to_xml(self):
        return ET.Element(self.tag_name, attrib={"value": self.value})


class TextListProperty(ElementProperty):
    """Separates each word of an element's text into a list"""

    value_types = list

    def __init__(self, tag_name, value=None):
        super().__init__(tag_name, value or [])

    @staticmethod
    def from_xml(element):
        return TextListProperty(element.tag, value=element.text.split(" "))

    def to_xml(self):
        if not self.value or len(self.value) < 1:
            return None

        elem = ET.Element(self.tag_name)
        elem.text = " ".join(self.value)
        return elem


class InlineValueListProperty(ElementProperty):
    """A list of values inside the text of the element, separated by spaces."""

    value_types = list

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or [])

    @staticmethod
    def from_xml(element: ET.Element):
        if element.text:
            values_strings = element.text.strip().replace("\n", " ").split(" ")
            values = [get_str_type(s) for s in values_strings if s]  # removes empty strings
        else:
            values = []
        return InlineValueListProperty(element.tag, values)

    def to_xml(self):
        if self.value is None:
            return

        element = ET.Element(self.tag_name)
        element.text = " ".join([str(x) for x in self.value])
        return element


class Vector4ListProperty(ElementProperty):
    value_types = list

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value or [])

    @classmethod
    def from_xml(cls, element: ET.Element):
        new = cls(element.tag, [])
        for line in (element.text or "").strip().split("\n"):
            coords = [c for c in line.split(",") if c.strip()]
            if not coords:
                continue
            if len(coords) != 4:
                return cls.read_value_error(element)

            new.value.append(Vector((float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))))

        return new

    def to_xml(self):
        element = ET.Element(self.tag_name)
        text = ["\n"]

        if not self.value:
            return

        for vec in self.value:
            if not isinstance(vec, Vector):
                raise TypeError(f"Vector4ListProperty can only contain Vector objects, not '{type(vec)}'!")
            for index, component in enumerate(vec):
                text.append(str(component))
                if index < len(vec) - 1:
                    text.append(", ")
            text.append("\n")

        element.text = "".join(text)

        return element


class ValueListProperty(ElementProperty):
    """Whitespace-separated scalars, written `per_line` to a row."""

    value_types = (list, type(None))
    per_line = 10
    # None guesses each value's type
    item_type = None
    format_item = staticmethod(format_value)

    def __init__(self, tag_name: str = None, value=None):
        super().__init__(tag_name or type(self).tag_name, value)

    @classmethod
    def from_xml(cls, element: ET.Element):
        text = element.text or ""
        if element.get("base") == "16":
            values = [int(s, 16) for s in text.split()]
        else:
            parse = cls.item_type or get_str_type
            values = [parse(s) for s in text.split()]
        return cls(element.tag, values)

    def to_xml(self):
        if self.value is None:
            return None
        element = ET.Element(self.tag_name)
        values = [self.format_item(v) for v in self.value]
        element.text = " ".join(values) if len(values) <= self.per_line else join_rows(values, self.per_line)
        return element


class ValueListPropertyRequired(ValueListProperty):
    """Same as ValueListProperty but defaults to an empty list, which it still writes."""

    def __init__(self, tag_name: str = None, value=None):
        super().__init__(tag_name, [] if value is None else value)

    def to_xml(self):
        return super().to_xml() if self.value else ET.Element(self.tag_name)


class ByteListProperty(ValueListProperty):
    def to_xml(self):
        if self.value is None:
            return None
        if len(self.value) <= self.per_line:
            return super().to_xml()
        element = ET.Element(self.tag_name, attrib={"base": "16"})
        element.text = join_rows([f"{v:02X}" for v in self.value], self.per_line)
        return element


class InlineMatrixProperty(ElementProperty):
    value_types = Matrix
    tag_name = "Item"

    def __init__(self, tag_name: str = "Item", value=None):
        super().__init__(tag_name, value if value is not None else Matrix())

    @staticmethod
    def from_xml(element: ET.Element):
        values = [float(s) for s in (element.text or "").split()]
        rows = [values[i : i + 4] for i in range(0, len(values), 4)]
        return InlineMatrixProperty(element.tag, Matrix(rows))

    def to_xml(self):
        if self.value is None:
            return None
        element = ET.Element(self.tag_name)
        element.text = " ".join(format_value(float(v)) for row in self.value for v in row)
        return element


class Vector4ListItemsProperty(ElementProperty):
    value_types = (list, type(None))

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value)

    @classmethod
    def from_xml(cls, element: ET.Element):
        values = [Vector4Property.from_xml(child).value for child in element.findall("Item")]
        return cls(element.tag, values)

    def to_xml(self):
        if self.value is None:
            return None
        element = ET.Element(self.tag_name)
        for vec in self.value:
            if not isinstance(vec, Vector):
                raise TypeError(f"{type(self).__name__} can only contain Vector objects, not '{type(vec)}'!")
            element.append(Vector4Property("Item", vec).to_xml())
        return element


class TextListItemsProperty(ElementProperty):
    value_types = (list, type(None))

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value)

    @classmethod
    def from_xml(cls, element: ET.Element):
        values = [child.text or "" for child in element.findall("Item")]
        return cls(element.tag, values)

    def to_xml(self):
        if self.value is None:
            return None
        element = ET.Element(self.tag_name)
        for text in self.value:
            item = ET.SubElement(element, "Item")
            item.text = text
        return element


class ColourListItemsProperty(ElementProperty):
    value_types = (list, type(None))

    def __init__(self, tag_name: str, value=None):
        super().__init__(tag_name, value)

    @classmethod
    def from_xml(cls, element: ET.Element):
        values = [
            (
                int(child.get("r", 0)),
                int(child.get("g", 0)),
                int(child.get("b", 0)),
                int(child.get("a", 0)),
            )
            for child in element.findall("Item")
        ]
        return cls(element.tag, values)

    def to_xml(self):
        if self.value is None:
            return None
        element = ET.Element(self.tag_name)
        for r, g, b, a in self.value:
            ET.SubElement(element, "Item", attrib={"r": str(r), "g": str(g), "b": str(b), "a": str(a)})
        return element


class HexValueProperty(ElementProperty):
    value_types = int

    def __init__(self, tag_name: str, value: int = 0):
        super().__init__(tag_name, value)

    @staticmethod
    def from_xml(element: ET.Element):
        text = element.get("value") or "0"
        return HexValueProperty(element.tag, int(text, 16 if text.lower().startswith("0x") else 10))

    def to_xml(self):
        return ET.Element(self.tag_name, attrib={"value": f"0x{self.value:016X}"})


class ByteValueListProperty(ValueListProperty):
    per_line = 16


class HexULongListProperty(ValueListProperty):
    per_line = 1
    format_item = staticmethod(lambda v: f"0x{v:016X}")

    @classmethod
    def from_xml(cls, element: ET.Element):
        return cls(element.tag, [int(s, 0) for s in (element.text or "").split()])


class RawDataProperty(ValueListProperty):
    value_types = (bytes, bytearray, type(None))
    per_line = 32
    format_item = staticmethod(lambda v: f"{v:02X}")

    @classmethod
    def from_xml(cls, element: ET.Element):
        return cls(element.tag, bytes(int(s, 16) for s in (element.text or "").split()))


class Vector4ListPropertyRequired(Vector4ListProperty):
    """Same as Vector4ListProperty but returns an empty element rather than None when the list is empty"""

    def to_xml(self):
        return super().to_xml() if self.value else ET.Element(self.tag_name)


class StructListProperty(ListProperty):
    """List of a single struct type, named once in the list's `itemType` attribute."""

    item_type_name = None

    def _do_to_xml(self):
        element = ET.Element(self.tag_name)
        element.set("itemType", self.item_type_name)
        for item in self.value:
            item_element = item.to_xml()
            item_element.attrib.pop("type", None)
            element.append(item_element)
        return element


class StructListPropertyRequired(StructListProperty, ListPropertyRequired):
    """Same as StructListProperty but returns an empty element rather than None when the list is empty"""


class PolymorphicListProperty(ListProperty):
    """List whose items each name their own class in a `type` attribute, looked up in `item_classes`."""

    item_classes = {}
    item_classes_by_hash = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # CodeX may write an item type as its name or as a collision string.
        cls.item_classes_by_hash = {hash_string_literal(n): c for n, c in cls.item_classes.items()}

    @classmethod
    def from_xml(cls, element: ET.Element):
        new = cls(element.tag)
        for child in element.findall("Item"):
            item_type = child.get("type")
            item_class = cls.item_classes_by_hash.get(hash_string_literal(item_type)) if item_type else None
            if item_class is None:
                logging.getLogger(__name__).warning(f"Unsupported '{element.tag}' item type '{item_type}'")
                continue
            new.value.append(item_class.from_xml(child))
        return new


class PolymorphicListPropertyRequired(PolymorphicListProperty, ListPropertyRequired):
    """Same as PolymorphicListProperty but returns an empty element rather than None when the list is empty"""
