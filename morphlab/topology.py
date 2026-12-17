"""Design specifications, not compiled hands. Sides relative to the palm."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Digit:
    name: str
    role: str
    mount: str
    lateral_deg: tuple | None = None
    dip_ratio: float | None = None
    mirror_of: str | None = None


def design(count=5, lateral_deg=10, dip_ratio=.65, omit='little'):
    if count not in (4,5,6) or lateral_deg<0: raise ValueError('unsupported design')
    names=['index','middle','ring','little']
    if count==4: names.remove(omit)
    digits=[Digit('thumb','opposer','radial')]
    digits.extend(Digit(n,'long',n,(-lateral_deg,lateral_deg),dip_ratio) for n in names)
    if count==6: digits.append(Digit('thumb_u','opposer','ulnar',mirror_of='thumb'))
    return digits


def opposition_pairs(digits):
    return [(a.name,b.name) for a in digits if a.role=='opposer' for b in digits if b.role=='long']
