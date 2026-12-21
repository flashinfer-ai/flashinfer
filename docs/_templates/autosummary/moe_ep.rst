{% if objname == "MoEEpCommunication" %}
{% include "autosummary/moe_ep_communication.rst" %}
{% elif objtype == "class" %}
{% include "autosummary/class_with_members.rst" %}
{% else %}
{% include "autosummary/base.rst" %}
{% endif %}
{% if objname == "MoEEpLayer" %}

Layer implementations
---------------------

.. autosummary::
   :toctree: .
   :nosignatures:
   :template: autosummary/class_with_members.rst

   MoEEpSplitLayer
   MoEEpMegaLayer
   MoEEpAutoLayer

Inputs
------

.. autosummary::
   :toctree: .
   :nosignatures:
   :template: autosummary/class_with_members.rst

   FleetParams
   MoEWeightPack
   MoEEpTensors
{% endif %}
