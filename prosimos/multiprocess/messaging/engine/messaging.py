"""The messaging methods SimBPMEnv inherits (docs/engine-internals.md, docs/messaging.md)."""
from prosimos.multiprocess.messaging.engine.conditions import Conditions
from prosimos.multiprocess.messaging.engine.estimate import Estimating
from prosimos.multiprocess.messaging.engine.fan_in import FanIn
from prosimos.multiprocess.messaging.engine.objects import ObjectCreation
from prosimos.multiprocess.messaging.engine.publishing import Publishing
from prosimos.multiprocess.messaging.engine.races import Races
from prosimos.multiprocess.messaging.engine.receiving import Receiving
from prosimos.multiprocess.messaging.engine.reporting import Reporting
from prosimos.multiprocess.messaging.engine.reservations import Reservations
from prosimos.multiprocess.messaging.engine.stepping import Stepping
from prosimos.multiprocess.messaging.engine.values import Values


class EngineMessaging(Stepping, Receiving, Races, Conditions, Values, Publishing, FanIn, Reservations, Estimating,
                      Reporting, ObjectCreation):
    """The methods the messaging adds to SimBPMEnv, which inherits them as they are (same names, same self)."""
