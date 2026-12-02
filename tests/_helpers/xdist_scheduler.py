"""Local loadgroup recovery fixes until they are in the pinned xdist release.

pytest-xdist 3.6.1 requeues completed groups after a worker exits, then sends
empty work batches. Workers wait for a next item before running their current
item, so all workers can wait forever while the controller waits for reports.
See pytest-dev/pytest-xdist#1323 and #1417. These three changes follow upstream
loadscope recovery: retain unfinished groups, wait for a replacement's own
collection, and supply its initial lookahead. Grouping, test outcomes and the
worker protocol remain owned by xdist.
"""

from xdist.scheduler.loadgroup import LoadGroupScheduling


class RestartSafeLoadGroupScheduling(LoadGroupScheduling):
    def remove_node(self, node):
        # Preserve completion flags inside a partly completed group, including
        # the original crash item. The superclass still reports that failure.
        self.assigned_work[node] = {
            scope: unit
            for scope, unit in self.assigned_work[node].items()
            if any(not completed for completed in unit.values())
        }
        return super().remove_node(node)

    def _reschedule(self, node):
        # A replacement may be registered while another worker exits, before
        # its collection has supplied the index mapping needed for dispatch.
        if node not in self.registered_collections:
            return
        super()._reschedule(node)

    def schedule(self):
        restarting = self.collection is not None
        super().schedule()
        if restarting:
            # The base class only supplies one unit on this path. A replacement
            # needs a next item (or shutdown) before it can run that first unit.
            for node in self.nodes:
                self._reschedule(node)
