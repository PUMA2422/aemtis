"""Live traffic input for the corridor.

The pieces, in the order data flows through them:

``probes``     where on the network live traffic is read: each entry road a
               few hundred metres before its junction, and each corridor
               link at its midpoint.
``providers``  traffic-data services (TomTom, HERE, Mapbox) behind one
               interface, each returning speed and free-flow speed per probe.
``feed``       polls the providers on a timer, falls back provider by
               provider and probe by probe, caches, and records history.
``history``    the SQLite store of every reading, so the estimator can look
               at the last few hours.
``estimator``  turns readings + recent history + weather into a traffic
               *state*: arrival rates, vehicle mix, speed distribution,
               platooning, initial densities, and congestion that is either
               ordinary or a likely incident.

Only traffic is read live.  Signal states are always the controller's own:
the simulation shows what *our* signals would do with today's traffic.
"""
