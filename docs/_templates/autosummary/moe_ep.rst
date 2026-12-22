{% if objname == "MoEEpCommunication" %}
{% include "autosummary/moe_ep_communication.rst" %}
{% elif objtype == "class" %}
{% include "autosummary/moe_ep_class.rst" %}
{% else %}
{% include "autosummary/base.rst" %}
{% endif %}
{% if objname == "MoEEpLayer" %}

Layer implementations
---------------------

.. autosummary::
   :toctree: .
   :nosignatures:
   :template: autosummary/moe_ep_class.rst

   MoEEpSplitLayer
   MoEEpMegaLayer
   MoEEpAutoLayer

Inputs
------

.. autosummary::
   :toctree: .
   :nosignatures:
   :template: autosummary/moe_ep_class.rst

   FleetParams
   MoEWeightPack
   MoEEpTensors
{% endif %}
